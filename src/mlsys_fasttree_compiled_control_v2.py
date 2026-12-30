"""Precompiled released FastTree dispatch for future matched charged controls.

Plans are specific to a known tree/layout/configuration. Exact phase offsets are
retained: Triton can specialize scalar zero/one and alignment. No serving plan
for an unknown future tree is implied. All fresh per-tree preparation remains
inside prepare; only compilation and creation of launch plans occur in warm.
This module requires a numerical/capture gate before performance measurement.
"""
import torch
from src.mlsys_fasttree_control_v2 import preparation, release, lse_reducer


def key(q, k, v, parents, setting):
    return (tuple(parents), setting, tuple(q.shape), tuple(k.shape), tuple(v.shape),
            str(q.dtype), str(k.dtype), str(v.dtype), str(q.device), str(k.device), str(v.device),
            q.stride(), k.stride(), v.stride())


def signature(m):
    return (tuple(m.q_tiles), tuple(m.kv_tiles), tuple(m.aux[11]), tuple(m.aux[12]),
            tuple((tuple(t.shape), t.stride(), str(t.dtype)) for t in m.aux[:11]))


def stage1_args(q, k, v, m, phase):
    aux = m.aux
    mid_o, mid_lse = aux[9:11]
    return (q, k, v, q.stride(0), q.stride(1), k.stride(0), k.stride(1),
            v.stride(0), v.stride(1), mid_o.stride(0), mid_o.stride(1), mid_lse.stride(0),
            *aux[:6], aux[12][phase], 1.0/(q.shape[-1]**.5), mid_o, mid_lse,
            q.shape[-1], q.shape[1]//k.shape[1], m.q_tiles[phase], m.kv_tiles[phase])


def stage2_args(m, out, lse):
    mid_o, mid_lse = m.aux[9:11]
    return (*m.aux[6:9], mid_o, mid_lse, out, lse, lse.stride(0),
            mid_o.stride(0), mid_o.stride(1), mid_lse.stride(0), out.stride(0),
            out.stride(1), out.shape[-1], 4)


class FastTreePlans:
    def __init__(self):
        self.plans = {}

    def warm(self, q, k, v, parents, setting):
        plan_key = key(q, k, v, parents, setting)
        if plan_key in self.plans:
            return self.plans[plan_key]['resources']
        m = preparation(parents, q.shape[1], k.shape[1], q.shape[-1], setting)
        kernels, grids, resources = [], [], []
        for phase, count in enumerate(m.aux[11]):
            if not count:
                kernels.append(None)
                grids.append(None)
                continue
            grid = (count, k.shape[1], 1)
            kernel = release()._fwd_fasttree_decode_stage1[grid](*stage1_args(q, k, v, m, phase))
            kernels.append(kernel)
            grids.append(grid)
            resources.append(dict(stage='stage1', phase=phase, node_offset=m.aux[12][phase],
                registers=kernel.n_regs, spills=kernel.n_spills, shared_bytes=kernel.metadata.shared))
        out = torch.empty_like(q)
        lse = torch.empty(q.shape[:2], device=q.device, dtype=torch.float32)
        grid = (*q.shape[:2], 1)
        reducer = lse_reducer()[grid](*stage2_args(m, out, lse))
        resources.append(dict(stage='reducer', registers=reducer.n_regs,
                              spills=reducer.n_spills, shared_bytes=reducer.metadata.shared))
        self.plans[plan_key] = dict(signature=signature(m), stages=kernels, grids=grids,
            reducer=reducer, reducer_grid=grid, resources=resources)
        return resources

    def prepare(self, q, k, v, parents, setting):
        plan_key = key(q, k, v, parents, setting)
        if plan_key not in self.plans:
            raise ValueError('unplanned FastTree tree/layout/configuration')
        plan = self.plans[plan_key]
        m = preparation(parents, q.shape[1], k.shape[1], q.shape[-1], setting)
        if signature(m) != plan['signature']:
            raise ValueError('FastTree preparation changed the compiled phase signature')
        runners = [None if kernel is None else kernel[grid]
                   for kernel, grid in zip(plan['stages'], plan['grids'])]
        reducer = plan['reducer'][plan['reducer_grid']]

        def execute(qi, ki, vi):
            out = torch.empty_like(qi)
            lse = torch.empty(qi.shape[:2], device=qi.device, dtype=torch.float32)
            for phase, runner in enumerate(runners):
                if runner is not None:
                    runner(*stage1_args(qi, ki, vi, m, phase))
            reducer(*stage2_args(m, out, lse))
            return out, lse

        execute.metadata = m
        execute.compiler_resources = plan['resources']
        return execute
