"""Pinned FastTree kernels with an exact verifier representation and LSE adapter.

Preparation honors mutated effective tile settings. GPU metadata tails cover
unmasked metadata loads. The LSE derivative only exposes stage-two normalizer.
All mapping, author preparation, padding, allocations and launches are charged
where host costs are measured. No performance claim is made by this adapter.
"""
from contextlib import redirect_stdout
from functools import lru_cache
import hashlib
import importlib.util
import inspect
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

ROOT=Path('results/mlsys/fasttree_source_audit_v1')


@lru_cache(maxsize=1)
def release():
    receipt=json.loads((ROOT/'sources.json').read_text())
    record=receipt['files']['kernel_bench/fasttree.py'];path=Path(record['path'])
    if hashlib.sha256(path.read_bytes()).hexdigest()!=record['sha256']:raise ValueError('FastTree source changed')
    spec=importlib.util.spec_from_file_location('_mlsys_fasttree_release_v1',path)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def cpu_preparation():
    module=release();source=inspect.getsource(module.fasttree_preparation)
    if source.count('with torch.device("cuda"):')!=1:raise ValueError('allocation context changed')
    source=source.replace('with torch.device("cuda"):', 'with torch.device("cpu"):')
    namespace=dict(module.__dict__);exec(compile(source,'<FastTree CPU allocation context>','exec'),namespace)
    return namespace['fasttree_preparation']


def mapped_tree(parents):
    if not parents or parents[0]!=0 or any(not 0<=p<i for i,p in enumerate(parents) if i):raise ValueError('invalid ordered parents')
    n=len(parents)
    nodes=[SimpleNamespace(parent=-1 if i==0 else parents[i],id=i,seqlen=1,num_children=1,requests=[]) for i in range(n)]
    for i in range(1,n):nodes[parents[i]].num_children+=1
    for query in range(n):
        node=query
        while True:
            nodes[node].requests.append(query)
            if node==0:break
            node=parents[node]
        nodes.append(SimpleNamespace(parent=query,id=n+query,seqlen=0,num_children=0,requests=[query]))
    return nodes,list(range(n+1))+[n]*n


CONFIGS={
    'author_default':dict(q_tiles=[64,16],kv_tiles=[32,32],threshold1=[132,528],threshold2=[132,132]),
    'small_static':dict(q_tiles=[4,4],kv_tiles=[16,16],threshold1=[0,0],threshold2=[0,0]),
    'small_adaptive':dict(q_tiles=[16,4],kv_tiles=[32,16],threshold1=[48,192],threshold2=[48,48]),
}


def preparation(parents,h,hk,d,setting='small_static',device='cuda'):
    module=release();config=CONFIGS[setting];nodes,pointers=mapped_tree(parents)
    params=module.FastTreeParams();params.set_values(.66,.33,.1)
    params.set_q_tile_sizes(list(config['q_tiles']));params.set_kv_tile_sizes(list(config['kv_tiles']));params.set_kv_group_num(h//hk)
    function=cpu_preparation() if device=='cpu' else module.fasttree_preparation
    with redirect_stdout(io.StringIO()):
        aux,assignments=function(nodes,pointers,len(parents),h,hk,d,[1024,128],list(config['threshold1']),list(config['threshold2']),params)
    aux=list(aux)
    # Author code pads32 indices; stage one may read a larger unmasked tile.
    extra=max(0,max(params.TSKs)-1-32)
    if extra:aux[0]=torch.cat((aux[0],torch.full((extra,),-1,device=aux[0].device,dtype=torch.int32)))
    return SimpleNamespace(aux=aux,q_tiles=list(params.TSQs),kv_tiles=list(params.TSKs),
        assignments=assignments,extra_tail_indices=extra,config=setting)


@lru_cache(maxsize=1)
def lse_reducer():
    source=Path(json.loads((ROOT/'sources.json').read_text())['files']['kernel_bench/fasttree.py']['path']).read_text()
    start=source.index('@triton.jit\ndef _fwd_fasttree_decoding_stage2(')
    end=source.index('\n\ndef _fasttree_decode_stage2(',start)
    kernel=source[start:end]
    if kernel.count('    O,\n')!=1:raise ValueError('reducer signature changed')
    kernel=kernel.replace('_fwd_fasttree_decoding_stage2','_fasttree_stage2_lse',1).replace('    O,\n','    O,\n    LSE,\n    stride_lse0,\n',1)
    kernel+='\n    tl.store(LSE + cur_req * stride_lse0 + cur_head + tl.arange(0, 1), tl.ravel(max_lse + tl.log(sum_exp)))\n'
    text='# Minimal LSE exposure of pinned Apache-2.0 FastTree stage two.\nimport triton\nimport triton.language as tl\n\n'+kernel
    path=Path('results/mlsys/fasttree_stage2_lse_v2.py')
    if path.exists() and path.read_text()!=text:raise ValueError('LSE derivative changed')
    if not path.exists():path.write_text(text)
    spec=importlib.util.spec_from_file_location('_mlsys_fasttree_lse_v2',path)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    return module._fasttree_stage2_lse


def prepare(q,k,v,parents,setting='small_static',output_lse=True):
    if q.shape[0]!=len(parents) or q.shape[-1]!=k.shape[-1] or k.shape!=v.shape:raise ValueError('invalid FastTree layout')
    m=preparation(parents,q.shape[1],k.shape[1],q.shape[-1],setting)
    module=release();reducer=lse_reducer() if output_lse else None
    def execute(qi,ki,vi):
        aux=m.aux;n,h,d=qi.shape;mid_o,mid_lse=aux[9:11]
        out=torch.empty_like(qi)
        module._fasttree_decode_stage1(qi,ki,vi,*aux[:6],1.0/(d**.5),mid_o,mid_lse,aux[11],aux[12],h,d,ki.shape[1],m.q_tiles,m.kv_tiles)
        if not output_lse:
            module._fasttree_decode_stage2(*aux[6:9],mid_o,mid_lse,out,n,h,d)
            return out
        lse=torch.empty((n,h),device=qi.device,dtype=torch.float32)
        reducer[(n,h)](*aux[6:9],mid_o,mid_lse,out,lse,lse.stride(0),mid_o.stride(0),mid_o.stride(1),mid_lse.stride(0),out.stride(0),out.stride(1),d,4)
        return out,lse
    execute.metadata=m
    return execute
