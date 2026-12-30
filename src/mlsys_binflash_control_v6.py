"""Pinned BinFlash forward controls; adaptation costs/scopes must be disclosed."""
import ast,hashlib,importlib.util,json,sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import torch,triton
ROOT=Path('results/mlsys/binflash_source_audit_v1')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
@lru_cache(None)
def release():
    tree=json.loads((ROOT/'tree.json').read_text());path=ROOT/'binflash/binflash_attention.py'
    blob=next(t for t in tree['tree'] if t['path']=='binflash/binflash_attention.py')['sha'];data=path.read_bytes()
    assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==blob
    spec=importlib.util.spec_from_file_location('_mlsys_binflash_release_v1',path)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    return module
@lru_cache(None)
def derivative():
    module=release();source=(ROOT/'binflash/binflash_attention.py').read_text()
    start=source.index('@triton.jit\ndef _gathered_fwd(');end=source.index('\n\n# ─── Dispatch & cache',start)
    original=source[start:end]
    text=original.replace('def _gathered_fwd(','def _binflash_gqa_natural(',1)
    text=text.replace('    H,\n','    H,\n    GQA_RATIO: tl.constexpr,\n',1)
    text=text.replace('    K_base = K + qvk_offset\n    V_base = V + qvk_offset',
        '    kv_offset = (off_hz // H).to(tl.int64) * (stride_qz // GQA_RATIO) + ((off_hz % H) // GQA_RATIO).to(tl.int64) * stride_qh\n    K_base = K + kv_offset\n    V_base = V + kv_offset')
    text=text.replace('m_i + tl.math.log2(l_i))','(m_i + tl.math.log2(l_i)) * 0.6931471805599453)')
    # Reversibility verifies the entire kernel except these declared adaptations.
    restored=text.replace('def _binflash_gqa_natural(','def _gathered_fwd(',1).replace('    GQA_RATIO: tl.constexpr,\n','',1)
    restored=restored.replace('    kv_offset = (off_hz // H).to(tl.int64) * (stride_qz // GQA_RATIO) + ((off_hz % H) // GQA_RATIO).to(tl.int64) * stride_qh\n    K_base = K + kv_offset\n    V_base = V + kv_offset','    K_base = K + qvk_offset\n    V_base = V + qvk_offset')
    restored=restored.replace('(m_i + tl.math.log2(l_i)) * 0.6931471805599453)','m_i + tl.math.log2(l_i))')
    assert ast.dump(ast.parse(restored))==ast.dump(ast.parse(original))
    path=Path('results/mlsys/binflash_gqa_natural_v1.py')
    text='''# MIT BinFlash derivative: only GQA head-base mapping and natural-LSE store.\nimport triton\nimport triton.language as tl\nfrom _mlsys_binflash_release_v1 import _gathered_fwd_inner\n\n'''+text+'\n'
    if path.exists():assert path.read_text()==text
    else:path.write_text(text)
    spec=importlib.util.spec_from_file_location('_mlsys_binflash_gqa_natural_v1',path)
    derived=importlib.util.module_from_spec(spec);sys.modules[spec.name]=derived;spec.loader.exec_module(derived)
    return derived._binflash_gqa_natural

def mask_for(parents,padded,device):
    n=len(parents);mask=torch.zeros((padded,padded),device=device,dtype=torch.bool)
    pairs=[]
    for i in range(n):
        k=i
        while True:
            pairs.append((i,k))
            if k==0:break
            k=parents[k]
    # Padded query rows attend one dummy key: no empty-row NaNs; live queries
    # never attend padded keys. No additional keys are visible to real queries.
    pairs.extend((i,n) for i in range(n,padded))
    index=torch.tensor(pairs,device=device,dtype=torch.long);mask[index[:,0],index[:,1]]=True
    return mask

def prepare(layers,parents,mode='gqa_natural',precise=True,warps=4,stages=1,tile=None):
    if mode not in ('gqa_natural','released_replicated'):raise ValueError('mode')
    n=len(parents)
    if not n or parents[0]!=0 or any(not 0<=p<i for i,p in enumerate(parents) if i):raise ValueError('parents')
    q,k,v=layers[0];h,hk,d=q.shape[1],k.shape[1],q.shape[2];ratio=h//hk
    if h%hk or d not in (128,256):raise ValueError('layout')
    padded=triton.cdiv(n,128)*128
    mask=mask_for(parents,padded,q.device)
    module=release()
    ci,nf,nt,mp,bm,bn,packed=module._dispatch_and_preprocess(mask,d)
    if tile is not None:
        bm,bn=tile
        if bm not in (16,32,64,128) or bn not in (32,64,128):raise ValueError('tile')
        blocks=mask.view(padded//bm,bm,padded//bn,bn).permute(0,2,1,3)
        coarse=blocks.any(dim=-1).any(dim=-1).to(torch.int8)+blocks.all(dim=-1).all(dim=-1).to(torch.int8)
        ci,nf,nt=module._build_gathered_indices(coarse.contiguous())
        # Dispatcher may discard packed metadata for dense experimental-D256
        # masks. The explicit tile override requests USE_PACKED=1, so obtain
        # that representation from the unchanged author preprocessing kernel.
        if mp is None:
            mp=module._fused_preproc_multigrain(mask,64,compute_fine=False,compute_bn128=False)['mask_packed']
        packed=1
    inputs=[]
    for q,k,v in layers:
        # Canonical head-major stores satisfy the released shared-offset contract.
        converted=[]
        for t in (q,k,v):
            heads=t.shape[1];x=torch.zeros((1,heads,padded,d),device=t.device,dtype=t.dtype)
            x[0,:,:n,:].copy_(t.transpose(0,1));converted.append(x)
        pq,pk,pv=converted
        if mode=='released_replicated':pk=pk.repeat_interleave(ratio,1);pv=pv.repeat_interleave(ratio,1)
        assert pq.stride(1)==pk.stride(1)==pv.stride(1)==padded*d
        inputs.append((pq,pk,pv))
    kernel=derivative() if mode=='gqa_natural' else module._gathered_fwd.fn
    def execute(i,options=None):
        opts=options or dict(warps=warps,stages=stages,precise=precise,maxnreg=None)
        launch=dict(num_warps=opts['warps'],num_stages=opts['stages'])
        if opts['maxnreg'] is not None:launch['maxnreg']=opts['maxnreg']
        q,k,v=inputs[i];o=torch.empty_like(q);lse=torch.empty((1,h,padded),device=q.device,dtype=torch.float32)
        args=[q,k,v,d**-.5,o,mask,mp,ci,nf,nt,lse,0.,*q.stride(),k.stride(2),k.stride(3),
            v.stride(2),v.stride(3),o.stride(2),o.stride(3),*mask.stride(),*mp.stride(),ci.stride(0),h]
        if mode=='gqa_natural':args.append(ratio)
        args.extend((padded,h))
        kernel[(triton.cdiv(n,bm),h)](*args,HEAD_DIM=d,BLOCK_M=bm,BLOCK_N=bn,
            USE_PACKED=packed,PRECISE=opts['precise'],APPROX_SOFTMAX=False,**launch)
        out=o[0,:,:n,:].transpose(0,1);normalizer=lse[0,:,:n].transpose(0,1)
        if mode=='released_replicated':normalizer=normalizer*0.6931471805599453
        return out,normalizer
    execute.holder=SimpleNamespace(inputs=inputs,mask=mask,metadata=(ci,nf,nt,mp),
        padded=padded,bm=bm,bn=bn,query_blocks=triton.cdiv(n,bm),mode=mode,precise=precise)
    return execute
