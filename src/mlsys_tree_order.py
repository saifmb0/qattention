"""Deterministic DFS order and exact column intervals for ordered tree masks.

This is a structural reference utility, not a new attention algorithm. After
DFS preorder, key k is visible to query q iff k <= q < subtree_end[k].
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class TreeOrder:
    permutation:tuple[int,...]  # new query/key index -> original index
    inverse:tuple[int,...]      # original index -> new index
    parents:tuple[int,...]      # parents in the new order
    subtree_end:tuple[int,...]  # exclusive descendant interval endpoints


def dfs_order(parents):
    p=tuple(parents)
    if not p or p[0]!=0 or any(type(value) is not int or not 0<=value<i for i,value in enumerate(p) if i):
        raise ValueError('expected nonempty ordered local parents')
    if type(p[0]) is not int:raise ValueError('parent indices must be integers')
    children=[[] for _ in p]
    for node in range(1,len(p)):children[p[node]].append(node)
    permutation=[];ends=[None]*len(p);stack=[(0,False)]
    while stack:
        node,exiting=stack.pop()
        if exiting:ends[node]=len(permutation)
        else:
            permutation.append(node);stack.append((node,True))
            stack.extend((child,False) for child in reversed(children[node]))
    inverse=[0]*len(p)
    for index,node in enumerate(permutation):inverse[node]=index
    return TreeOrder(tuple(permutation),tuple(inverse),tuple(inverse[p[node]] for node in permutation),tuple(ends[node] for node in permutation))


def descendants(parents):
    """Visible query indices for each key, in original query order."""
    dfs_order(parents)  # checks the caller contract
    result=[[] for _ in parents]
    for query in range(len(parents)):
        key=query
        while True:
            result[key].append(query)
            if key==0:break
            key=parents[key]
    return result


def lower_mask_runs(visible,n):
    """Masked intervals below a self-visible diagonal entry in one column."""
    if not visible or visible!=sorted(set(visible)) or not 0<=visible[0]<=visible[-1]<n:
        raise ValueError('expected sorted distinct visible query indices')
    return sum(b>a+1 for a,b in zip(visible,visible[1:]))+(visible[-1]<n-1)


def verify_intervals(parents,order):
    """Check every query/key contribution independently of DFS construction."""
    allowed=descendants(parents);n=len(parents)
    if sorted(order.permutation)!=list(range(n)):raise ValueError('invalid permutation')
    for key,queries in enumerate(allowed):
        mapped=sorted(order.inverse[q] for q in queries);new_key=order.inverse[key]
        if mapped!=list(range(new_key,order.subtree_end[new_key])):
            raise ValueError('DFS interval does not reproduce ancestor visibility')
    return sum(map(len,allowed))
