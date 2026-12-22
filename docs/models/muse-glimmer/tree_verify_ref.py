#!/usr/bin/env python3
"""tree_verify_ref.py — host-side reference + offline validator for DFlash-2
best-first TREE verification on Muse Glimmer (mission T2).

Prototypes the LOGIC the next session ports to HIP kernels. It is a design
reference + validator, NOT a performance measurement: true tree gain requires
the trunk to score branched tokens (kernel work — see NEXT_RUN_BACKLOG T2).

Background
----------
The DFlash-2 drafter already computes, every round, a per-position top-k
lattice (`candidate_ids`, ordered by the selector) but discards everything
but the single best path (linear verify commits one chain). Tree verification
lays a small best-first TREE (<= MAX_NODES nodes) over that lattice and
verifies it in the SAME 16-row forward pass, committing the longest path the
trunk agrees with. Because the trunk verifies every row regardless, the output
is byte-identical to no-drafter greedy (exact, not approximate).

Why a tree can win even though decode is weight-bandwidth-bound: a Forward
reads the trunk weights once regardless of row count, so verifying 16 tree
nodes costs ~the same GEMM time as 16 linear rows. On high-acceptance
workloads (reasoning/code) the tree trades the *shape* of the 16 rows (a line
-> branches at shallow, high-acceptance depths) for more committed tokens at
~zero extra weight traffic. On prose (low acceptance) EXP-1 showed extra width
loses, so the tree must not force width there.

The four kernel pieces this mirrors (NEXT_RUN_BACKLOG T2 / Form A):
  build_tree  -> tree_build   (best-first node selection over the lattice)
  tree_meta   -> tree_meta    (per-node token/depth/parent/ancestor bitmask)
  accept_tree -> tree_accept  (longest trunk-consistent root path)
  move_kv     -> tree_move_kv (gather accepted path KV to sequential slots)

path_scores decision (resolved in-source, dflash_kernels.hip FinalizeSelector):
under greedy the selector exports only `candidate_ids` (PRE-transition order)
+ one-hot probs; the true ranking `path_scores = top_scores + low-rank
transition` is computed but NOT exported. build_tree() ranks by lattice order
(a faithful-enough proxy); exporting path_scores is an optional later
refinement to the qwen36_a3b-shared selector (needs its own parity gate).
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Callable, List, Sequence, Union

MAX_NODES = 16  # tree nodes beyond the anchor row (kMaxVerifyRows-1 = 16)


@dataclass
class Node:
    token: int      # proposed token at this node
    depth: int      # distance from the anchor; the anchor's children are depth 1
    parent: int     # row index of the parent (0 = anchor); always < this row
    ancestors: int  # bitmask of ancestor ROW indices (bit 0 = anchor); no self bit
    rank: int = 0   # selector rank of this token within its position's lattice


# --------------------------------------------------------------------------
# tree_build: best-first expansion over the per-position lattice.
# --------------------------------------------------------------------------
def build_tree(lattice: Sequence[Sequence[int]], max_nodes: int = MAX_NODES,
               score: Callable[[int, int], float] | None = None,
               branch: int = 4) -> List[Node]:
    """Build a best-first tree over `lattice` (lattice[j] = candidate tokens
    for draft position j, best-first). Returns nodes in pop order (rows 1..);
    row 0 is the implicit anchor.

    Invariants (checked by validate()): <= max_nodes nodes; every node's parent
    row precedes it; depth == parent.depth + 1; ancestor mask references only
    earlier rows and excludes the node's own row.

    Best-first: a max-priority frontier (we minimize `score`) pops the most
    promising node and pushes its top-`branch` children from the next lattice
    position. Default score favors shallow nodes then low selector rank, which
    matches the greedy acceptance profile (pos1 ~75% -> pos15 ~8%): branch wide
    and early, go deep only where the drafter is confident. The policy is a
    tunable design choice, not a correctness matter.
    """
    if score is None:
        score = lambda depth, rank: depth * 1000.0 + rank  # noqa: E731
    if not lattice:
        return []

    nodes: List[Node] = []
    # frontier entry: (priority, depth, parent_row, token, rank)
    frontier: list = []
    for rank, tok in enumerate(lattice[0]):  # anchor expands to top-`branch`
        if rank >= branch:
            break
        heapq.heappush(frontier, (score(1, rank), 1, 0, tok, rank))

    while frontier and len(nodes) < max_nodes:
        _pri, depth, parent_row, tok, rank = heapq.heappop(frontier)
        row = len(nodes) + 1  # this node's row index (anchor is row 0)
        if parent_row == 0:
            anc = 1  # anchor bit
        else:
            anc = nodes[parent_row - 1].ancestors | (1 << parent_row)
        nodes.append(Node(token=tok, depth=depth, parent=parent_row,
                          ancestors=anc, rank=rank))
        # Children come from the next lattice position, top-`branch` only.
        if depth < len(lattice):
            for r, t in enumerate(lattice[depth]):
                if r >= branch:
                    break
                heapq.heappush(frontier, (score(depth + 1, r), depth + 1,
                                          row, t, r))
    return nodes


# --------------------------------------------------------------------------
# tree_meta: per-row arrays the kernels consume.
# --------------------------------------------------------------------------
def tree_meta(nodes: Sequence[Node], anchor_pos: int) -> dict:
    """Per-row metadata for a tree-verify forward (row 0 = anchor):
      token[row]        proposed token (None for the anchor)
      depth[row]        position = anchor_pos + depth
      parent[row]       parent row index (-1 for the anchor)
      ancestor_mask[row]uint32 bitmask: ancestors + self (node attends to both)
    """
    token: List = [None]
    depth = [0]
    parent = [-1]
    mask = [1]  # anchor attends to itself (bit 0)
    for i, n in enumerate(nodes):
        row = i + 1
        token.append(n.token)
        depth.append(n.depth)
        parent.append(n.parent)
        mask.append(n.ancestors | (1 << row))  # ancestors + self bit
    return {"token": token, "depth": depth, "parent": parent,
            "ancestor_mask": mask, "position": [anchor_pos + d for d in depth]}


# --------------------------------------------------------------------------
# tree_accept: longest trunk-consistent root path.
# --------------------------------------------------------------------------
def accept_tree(meta: dict,
                trunk_argmax: Union[Callable[[int], int], Sequence[int]]
                ) -> tuple[int, List[int]]:
    """Return (accepted_len, accepted_rows).

    `trunk_argmax[row]` is the trunk's argmax token for that row (callable or
    sequence). A row is *valid* iff trunk_argmax[row] == token[row] AND its
    parent is valid. accepted_rows is the longest valid root-to-node path
    (inclusive of the anchor row 0); accepted_len = len(accepted_rows) - 1.
    """
    am = trunk_argmax if callable(trunk_argmax) else (lambda r: trunk_argmax[r])
    n_rows = len(meta["token"])
    valid = [False] * n_rows
    valid[0] = True
    best: List[int] = [0]
    for r in range(1, n_rows):
        if am(r) == meta["token"][r] and valid[meta["parent"][r]]:
            valid[r] = True
            path = [r]
            p = meta["parent"][r]
            while p > 0:
                path.append(p)
                p = meta["parent"][p]
            path.append(0)
            path.reverse()
            if len(path) > len(best):
                best = path
        else:
            valid[r] = False
    return len(best) - 1, best


def accept_linear(drafts: Sequence[int], trunk_wants: Sequence[int]) -> int:
    """Linear speculative acceptance for comparison: commit the longest prefix
    of `drafts` where drafts[j] == trunk_wants[j]; stop at the first mismatch.
    Returns the number of accepted draft tokens."""
    acc = 0
    for j, d in enumerate(drafts):
        if j < len(trunk_wants) and trunk_wants[j] == d:
            acc += 1
        else:
            break
    return acc


# --------------------------------------------------------------------------
# tree_move_kv: gather the accepted path's KV into sequential slots.
# --------------------------------------------------------------------------
def move_kv(accepted_rows: Sequence[int]) -> List[tuple[int, int]]:
    """Map accepted tree rows to sequential KV slots. Returns (src_row,
    dst_slot) pairs in committed order for the tree rows (depth>=1); the anchor
    (row 0) KV already sits at its sequential position. The kernel copies each
    accepted row's staged K/V into dst_slot (applying ring write for SWA
    layers); rejected rows' staged KV is discarded."""
    plan = []
    slot = 0
    for r in accepted_rows:
        if r == 0:
            continue
        plan.append((r, slot))
        slot += 1
    return plan


# --------------------------------------------------------------------------
# Offline validator (assert-based self-check) + gain-mechanism demo.
# --------------------------------------------------------------------------
def _check_invariants(nodes: Sequence[Node]) -> None:
    assert len(nodes) <= MAX_NODES, "tree exceeds node budget"
    for i, n in enumerate(nodes):
        row = i + 1
        assert 0 <= n.parent < row, f"node {row}: parent {n.parent} not before child"
        if n.parent == 0:
            assert n.depth == 1, f"node {row}: anchor child must be depth 1"
        else:
            assert n.depth == nodes[n.parent - 1].depth + 1, \
                f"node {row}: depth {n.depth} != parent depth+1"
        assert n.ancestors < (1 << row), \
            f"node {row}: ancestor mask references row >= {row}"
        assert not (n.ancestors >> row) & 1, f"node {row}: self bit in ancestors"


def validate() -> None:
    """Assert-based self-check of the tree logic on synthetic lattices."""
    # 1. Confident linear drafter (branch=1 -> a pure chain): the trunk
    #    confirms every proposed token, so the tree commits the full depth.
    lattice = [[10 + j, 90 + j] for j in range(15)]
    nodes = build_tree(lattice, branch=1)
    _check_invariants(nodes)
    # branch=1 chain fills the lattice depth (MaxDrafts=15 positions).
    assert len(nodes) == len(lattice) == 15, "branch=1 chain fills lattice depth"
    assert len(nodes) <= MAX_NODES
    meta = tree_meta(nodes, anchor_pos=100)
    assert len(meta["token"]) == len(nodes) + 1
    assert meta["position"][0] == 100
    # Trunk confirms the whole proposed tree -> accept everything.
    row_token = {i + 1: n.token for i, n in enumerate(nodes)}
    acc_len, acc_rows = accept_tree(meta, lambda r: row_token.get(r, -1))
    assert acc_len == len(nodes), "confident tree should accept all nodes"
    plan = move_kv(acc_rows)
    assert [d for _, d in plan] == list(range(len(plan))), "KV slots sequential"
    assert len(plan) == len(nodes), "every accepted node gathered"

    # 2. Node budget respected on a wide lattice (16 candidates x 15 positions).
    wide = [[i * 100 + c for c in range(16)] for i in range(15)]
    wn = build_tree(wide)
    _check_invariants(wn)
    assert len(wn) <= MAX_NODES

    # 3. Degenerate lattices must not crash.
    assert build_tree([]) == []
    assert build_tree([[]]) == []
    assert accept_tree(tree_meta(build_tree([]), 0), lambda r: -1) == (0, [0])

    # 4. Ancestor masks are correct on a branching tree.
    bn = build_tree([[1, 2], [3, 4], [5, 6], [7]])
    _check_invariants(bn)
    bmeta = tree_meta(bn, anchor_pos=0)
    for i, n in enumerate(bn):
        r = i + 1
        # self bit set
        assert (bmeta["ancestor_mask"][r] >> r) & 1
        # anchor bit set for every tree node
        assert bmeta["ancestor_mask"][r] & 1
        # parent bit set
        assert (bmeta["ancestor_mask"][r] >> n.parent) & 1

    print(f"validate: OK — build_tree/tree_meta/accept_tree/move_kv invariants "
          f"hold (confident tree {len(nodes)} nodes, budget {MAX_NODES})")


def demo_gain() -> None:
    """Show the gain MECHANISM on a synthetic case (NOT a real measurement):
    the drafter's top-1 is a trap the trunk rejects, but its top-2 branch is
    what the trunk wants. Linear commits 0 drafts; the tree commits deeper."""
    # Trunk's true greedy continuation at depths 1,2,3.
    true_tokens = [2, 3, 4]
    # Drafter lattice: depth-1 top-1 is the trap (1); top-2 (2) is what the
    # trunk actually wants. Deeper positions carry the matching continuations.
    lattice = [[1, 2], [3], [4]]
    nodes = build_tree(lattice, branch=2)
    meta = tree_meta(nodes, anchor_pos=0)
    # Simplified trunk model: at depth d the trunk wants true_tokens[d-1]
    # regardless of branch; accept_tree's parent-validity then rejects the trap
    # branch and keeps the deepest consistent path.
    trunk = lambda r: (true_tokens[meta["depth"][r] - 1]
                       if meta["depth"][r] >= 1 else -1)
    tree_len, tree_rows = accept_tree(meta, trunk)
    # Linear proposes the rank-0 path [1,3,4]; the trunk wants 2 first.
    lin = accept_linear([1, 3, 4], true_tokens)
    print(f"demo_gain: linear accepted {lin} draft token(s); tree accepted "
          f"{tree_len} via branching (rows {tree_rows}) — mechanism demo only")


if __name__ == "__main__":
    validate()
    demo_gain()