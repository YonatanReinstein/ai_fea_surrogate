"""Logical (i, j, k) grid of a conforming hex mesh, from its connectivity only.

Any all-hex mesh whose elements are cells of one structured grid (with holes)
gets one integer grid point per node; a mesh that is not such a grid is
detected (assertion), never silently mis-indexed."""
import collections

import numpy as np

# corner positions of an 8-node hex in its own (a, b, c) axes
CORNERS = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)])
# the 6 faces as local corner lists
FACES = [[l for l in range(8) if CORNERS[l][a] == s] for a in range(3) for s in (0, 1)]
# local corner -> the corner across the hex along axis a
ACROSS = [[next(m for m in range(8) if (CORNERS[m] == np.where(np.arange(3) == a, 1 - CORNERS[l], CORNERS[l])).all())
           for l in range(8)] for a in range(3)]


def grid_index(elements, coords=None):
    """elements (E,8) -> ((N,3) int grid point of every node, grid shape (3,)).

    Walks the elements through shared faces: a neighbour's far face lies one step
    beyond the shared face, in the direction away from the element it was reached
    from. With coords, the logical axes are ordered and oriented to follow x, y, z
    (best correlation), so a grid flip is a coordinate mirror."""
    E = np.asarray(elements)
    N = int(E.max()) + 1
    by_face = collections.defaultdict(list)
    for e, row in enumerate(E.tolist()):
        for f, c in enumerate(FACES):
            by_face[tuple(sorted(row[l] for l in c))].append((e, f))
    assert max(map(len, by_face.values())) <= 2, "a face is shared by more than two elements"
    pos = {int(n): CORNERS[l] for l, n in enumerate(E[0])}
    seen, queue = {0}, collections.deque([0])
    while queue:
        e = queue.popleft()
        for f, corners in enumerate(FACES):
            for g, fg in by_face[tuple(sorted(int(E[e][l]) for l in corners))]:
                if g in seen:
                    continue
                a, ag = f // 2, fg // 2
                l0 = corners[0]
                step = pos[int(E[e][l0])] - pos[int(E[e][ACROSS[a][l0]])]        # out of e, into g
                for l in FACES[fg]:
                    near, far = int(E[g][l]), int(E[g][ACROSS[ag][l]])
                    p = pos[near] + step
                    if far in pos:
                        assert (pos[far] == p).all(), "mesh is not one structured grid (inconsistent node index)"
                    else:
                        pos[far] = p
                seen.add(g)
                queue.append(g)
    assert len(seen) == len(E), "mesh is not face-connected"
    assert len(pos) == N, "nodes without an element"
    I = np.array([pos[n] for n in range(N)], dtype=np.int64)
    if coords is not None:
        c = np.array([[np.corrcoef(I[:, a], coords[:, k])[0, 1] for a in range(3)] for k in range(3)])
        order = np.abs(c).argmax(1)
        assert sorted(order) == [0, 1, 2], "logical axes do not follow x, y, z"
        I = I[:, order] * np.sign(c[np.arange(3), order]).astype(np.int64)
    I = I - I.min(0)
    assert len(np.unique(I, axis=0)) == N, "two nodes on one grid point (mesh folds over itself)"
    return I, tuple(int(x) for x in I.max(0) + 1)


def tile_pitch(index, elements, elem_tile):
    """(cells per tile in the plane, empty points to add before each axis so that
    every tile starts at a multiple of it). Cells outside the regular tiling (a pad
    at one end) count to their tile in elem_tile, so tiles are located by their ends."""
    index, elements, elem_tile = np.asarray(index), np.asarray(elements), np.asarray(elem_tile)
    pts = [index[np.unique(elements[elem_tile == k])] for k in np.unique(elem_tile)]
    lo, hi = np.array([p.min(0) for p in pts]), np.array([p.max(0) for p in pts])
    pitch = int((hi - lo)[:, 1:].min())
    lead = [0, 0, 0]
    for a in (1, 2):
        assert len(set(hi[:, a] % pitch)) == 1, "tiles do not repeat at a fixed pitch"
        lead[a] = int(-hi[0, a] % pitch)
        inner = lo[:, a] > lo[:, a].min()
        assert ((lo[inner, a] + lead[a]) % pitch == 0).all(), "tiles do not repeat at a fixed pitch"
    return pitch, tuple(lead)
