"""Collision-free joint-space transits for one arm: RRT-Connect + shortcut smoothing, with the safety shell
(reach.CLEAR, MuJoCo floor + scan point cloud) checked at every state and along every edge (DQ_CHECK).

Used for every move that is not a cleaning stroke: park -> approach pose, between strokes, back to park.
A straight joint-space move from the parked pose into the cabin cuts through the roof edge and door frames
(measured: -14 mm on the scan), so transits are always planned.

    q_path = plan(model, data, arm, q_from, q_to, rng)      # list of joint vectors, or None
"""
import numpy as np

import mujoco

import reach as R

STEP = 0.06              # max joint-space step per extension (m or rad, inf-norm)
DQ_CHECK = 0.02          # edge check resolution
MAX_ITERS = 4000


def clear(model, data, arm, q):
    data.qpos[arm.qadr] = q
    mujoco.mj_fwdPosition(model, data)
    return R.shell_contacts(model, data, arm)[0] >= R.CLEAR


def edge_clear(model, data, arm, a, b):
    n = max(1, int(np.max(np.abs(b - a)) / DQ_CHECK))
    for k in range(1, n + 1):
        if not clear(model, data, arm, a + (b - a) * k / n):
            return False
    return True


def _steer(a, b):
    d = b - a
    m = np.max(np.abs(d))
    return b.copy() if m <= STEP else a + d * (STEP / m)


def _sample(arm, rng, goal_bias, goal):
    if rng.random() < goal_bias:
        return goal.copy()
    q = rng.uniform(arm.lo, arm.hi)
    q[1] = rng.uniform(max(arm.lo[1], 0.9), arm.hi[1])     # keep the mast mostly high: it is the free space
    return q


def _extend(model, data, arm, tree, parents, target):
    i = int(np.argmin(np.max(np.abs(np.array(tree) - target), axis=1)))
    qn = _steer(tree[i], target)
    if edge_clear(model, data, arm, tree[i], qn):
        tree.append(qn)
        parents.append(i)
        return len(tree) - 1, np.allclose(qn, target)
    return None, False


def _path(tree, parents, i):
    out = []
    while i is not None and i >= 0:
        out.append(tree[i])
        i = parents[i]
    return out[::-1]


def plan(model, data, arm, q_from, q_to, rng, iters=MAX_ITERS):
    q_from, q_to = np.asarray(q_from, float), np.asarray(q_to, float)
    if not (clear(model, data, arm, q_from) and clear(model, data, arm, q_to)):
        return None
    if edge_clear(model, data, arm, q_from, q_to):
        return [q_from, q_to]
    A, Ap, B, Bp = [q_from], [-1], [q_to], [-1]
    for it in range(iters):
        target = _sample(arm, rng, 0.1, B[-1] if it % 2 else q_to)
        ia, _ = _extend(model, data, arm, A, Ap, target)
        if ia is not None:
            # connect B towards the new node greedily
            while True:
                ib, reached = _extend(model, data, arm, B, Bp, A[ia])
                if ib is None:
                    break
                if reached:
                    pa, pb = _path(A, Ap, ia), _path(B, Bp, ib)
                    path = pa + pb[::-1][1:]
                    if not np.allclose(path[0], q_from):
                        path = path[::-1]
                    return shortcut(model, data, arm, path, rng)
        A, Ap, B, Bp = B, Bp, A, Ap
    return None


def shortcut(model, data, arm, path, rng, tries=150):
    path = [np.asarray(p) for p in path]
    for _ in range(tries):
        if len(path) < 3:
            break
        i, j = sorted(rng.choice(len(path), 2, replace=False))
        if j - i < 2:
            continue
        if edge_clear(model, data, arm, path[i], path[j]):
            path = path[:i + 1] + path[j:]
    return path


def densify(path, fps, speed):
    """Frames along a path at `fps`, with joint-space speed `speed` (inf-norm units per second)."""
    frames = [np.asarray(path[0])]
    for a, b in zip(path[:-1], path[1:]):
        n = max(1, int(np.max(np.abs(b - a)) / speed * fps))
        frames += [a + (b - a) * k / n for k in range(1, n + 1)]
    return frames
