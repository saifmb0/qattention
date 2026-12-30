"""Packed independent forests under an empty shared root; unchanged author GPU kernels.

Zero-KV root and zero-KV per-token request leaves encode verifier queries. Author
preparation, selected per-tree policy and natural-LSE adapter are preserved.
This is prepared execution only: no charged preparation or optimal tuning claim.
"""
from collections import Counter
from contextlib import redirect_stdout
import io
from types import SimpleNamespace
import torch
from src.mlsys_fasttree_control_v2 import release,CONFIGS
from src.mlsys_fasttree_compiled_control_v2 import stage1_args,stage2_args,lse_reducer

def mapped_forest(forest):
    total=sum(map(len,forest))
    nodes=[SimpleNamespace(parent=-1,id=0,seqlen=0,num_children=len(forest),requests=list(range(total)))]
    offset=0
    for parents in forest:
        if not parents or parents[0]!=0 or any(not 0<=p<i for i,p in enumerate(parents) if i):raise ValueError('invalid forest parents')
        local=[SimpleNamespace(parent=0 if i==0 else 1+offset+parents[i],id=1+offset+i,seqlen=1,num_children=1,requests=[]) for i in range(len(parents))]
        for i in range(1,len(parents)):local[parents[i]].num_children+=1
        for query in range(len(parents)):
            node=query
            while True:
                local[node].requests.append(offset+query)
                if node==0:break
                node=parents[node]
        nodes.extend(local);offset+=len(parents)
    nodes.extend(SimpleNamespace(parent=1+query,id=1+total+query,seqlen=0,num_children=0,requests=[query]) for query in range(total))
    pointers=[0,0]+list(range(1,total+1))+[total]*total
    assert len(pointers)==len(nodes)+1
    return nodes,pointers

def verify_metadata(aux,forest):
    kv,koff,klen,queries,qoff,qlen=(x.tolist() for x in aux[:6]);total=sum(map(len,forest));actual=[Counter() for _ in range(total)]
    for ko,kl,qo,ql in zip(koff,klen,qoff,qlen):
        for query in queries[qo:qo+ql]:actual[query].update(kv[ko:ko+kl])
    start=0;pairs=0
    for parents in forest:
        for query in range(len(parents)):
            node=query;expected=Counter()
            while True:
                expected[start+node]+=1
                if node==0:break
                node=parents[node]
            if actual[start+query]!=expected:raise ValueError('author forest contribution multiset differs')
            pairs+=sum(expected.values())
        start+=len(parents)
    return pairs

def prepare(q,k,v,forest,setting):
    n,h,d=q.shape;hk=k.shape[1]
    if any(t.stride(-1)!=1 for t in (q,k,v)):raise ValueError('author FastTree requires contiguous features')
    if n!=sum(map(len,forest)) or k.shape!=v.shape or k.shape[0]!=n or k.shape[-1]!=d or h%hk:raise ValueError('forest QKV contract')
    module=release();config=CONFIGS[setting];nodes,pointers=mapped_forest(forest)
    params=module.FastTreeParams();params.set_values(.66,.33,.1)
    params.set_q_tile_sizes(list(config['q_tiles']));params.set_kv_tile_sizes(list(config['kv_tiles']));params.set_kv_group_num(h//hk)
    with redirect_stdout(io.StringIO()):
        aux,assignments=module.fasttree_preparation(nodes,pointers,n,h,hk,d,[1024,128],list(config['threshold1']),list(config['threshold2']),params)
    aux=list(aux);pairs=verify_metadata(aux,forest)
    extra=max(0,max(params.TSKs)-1-32)
    if extra:aux[0]=torch.cat((aux[0],torch.full((extra,),-1,device=aux[0].device,dtype=torch.int32)))
    m=SimpleNamespace(aux=aux,q_tiles=list(params.TSQs),kv_tiles=list(params.TSKs),assignments=assignments,extra_tail_indices=extra,config=setting)
    kernels=[];resources=[]
    for phase,count in enumerate(aux[11]):
        if not count:kernels.append(None);continue
        grid=(count,hk,1);kernel=module._fwd_fasttree_decode_stage1[grid](*stage1_args(q,k,v,m,phase));kernels.append(kernel[grid])
        resources.append(dict(stage='stage1',phase=phase,offset=aux[12][phase],registers=kernel.n_regs,spills=kernel.n_spills,shared_bytes=kernel.metadata.shared))
    out=torch.empty_like(q);lse=torch.empty(q.shape[:2],device=q.device,dtype=torch.float32);grid=(*q.shape[:2],1)
    compiled=lse_reducer()[grid](*stage2_args(m,out,lse));reducer=compiled[grid]
    resources.append(dict(stage='reducer',registers=compiled.n_regs,spills=compiled.n_spills,shared_bytes=compiled.metadata.shared))
    def execute():
        out=torch.empty_like(q);lse=torch.empty(q.shape[:2],device=q.device,dtype=torch.float32)
        for phase,runner in enumerate(kernels):
            if runner is not None:runner(*stage1_args(q,k,v,m,phase))
        reducer(*stage2_args(m,out,lse));return out,lse
    execute.metadata=m;execute.compiler_resources=resources;execute.nodes=sum(x>0 for x in aux[11])+1;execute.query_key_pairs=pairs
    return execute
