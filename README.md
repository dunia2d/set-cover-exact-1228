# Exact Set Cover Solver

Exact minimum set cover solver (Python 3, standard library only).

Reads the batch from the single file in `/input` and writes one answer per
instance (fewest subsets covering the universe, or `-1`) to `/output`.

Approach: bitmask subsets with dominated/essential reduction, elements
relabeled by degree, dual-feasible weights from a primal-dual raising pass
for a lower bound, greedy variants for an upper bound, then a decision DFS
for k = lower bound, lower bound + 1, ... pruned by the dual bound, an
element packing, best-gain and top-k-gains bounds, with a transposition
table. The first feasible k is the exact minimum.
