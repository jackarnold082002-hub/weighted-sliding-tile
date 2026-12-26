"""Weighted sliding-tile puzzle: exact minimum total moving cost.

Input: /input/<id>.in -- first line T. Each puzzle: a line k (3 or 4),
k lines of k integers (the board, 0 = blank), then one line with the
moving costs of tiles 1..k*k-1. A move slides a tile into the blank and
costs that tile's moving cost.
Output: /output/<id>.out -- one integer per puzzle: the minimum total
cost to reach the goal (tiles in order, blank last), or -1 if unreachable.

Solver: A* with the admissible heuristic h = sum over tiles t of
cost[t] * manhattan(t): tile t must move at least its Manhattan distance
times, each such move costs cost[t], and every other move adds >= 0.
"""
import os
import sys
from heapq import heappush, heappop


def solve_one(k, board, costs):
    n = k * k
    goal = tuple(range(1, n)) + (0,)
    if board == goal:
        return 0
    # Solvability: parity of inversions plus blank row (from bottom) for
    # even widths; inversions alone for odd widths.
    tiles = [t for t in board if t]
    inv = 0
    for i in range(len(tiles)):
        ti = tiles[i]
        for j in range(i + 1, len(tiles)):
            if ti > tiles[j]:
                inv += 1
    blank = board.index(0)
    if k % 2 == 1:
        if inv % 2 == 1:
            return -1
    else:
        row_from_bottom = k - (blank // k)
        if (inv + row_from_bottom) % 2 == 0:
            return -1
    grow = [0] * n
    gcol = [0] * n
    for t in range(1, n):
        grow[t] = (t - 1) // k
        gcol[t] = (t - 1) % k
    manh = [[0] * n for _ in range(n)]
    for t in range(1, n):
        ct = costs[t]
        for p in range(n):
            manh[t][p] = ct * (abs(p // k - grow[t]) + abs(p % k - gcol[t]))
    nb = []
    for p in range(n):
        r, c = divmod(p, k)
        lst = []
        if r > 0:
            lst.append(p - k)
        if r < k - 1:
            lst.append(p + k)
        if c > 0:
            lst.append(p - 1)
        if c < k - 1:
            lst.append(p + 1)
        nb.append(lst)

    def heuristic(state):
        h = 0
        for p, t in enumerate(state):
            if t:
                h += manh[t][p]
        return h

    start = tuple(board)
    # The heuristic is maintained incrementally: moving tile t from q into
    # the blank at bp changes h by manh[t][bp] - manh[t][q] exactly.
    open_heap = [(heuristic(start), 0, heuristic(start), start, blank)]
    best = {start: 0}
    while open_heap:
        _f, g, h, state, bp = heappop(open_heap)
        if state == goal:
            return g
        if g > best.get(state, 1 << 62):
            continue
        lst = list(state)
        for q in nb[bp]:
            t = lst[q]
            lst[bp], lst[q] = lst[q], lst[bp]
            nxt = tuple(lst)
            lst[bp], lst[q] = lst[q], lst[bp]
            ng = g + costs[t]
            if ng < best.get(nxt, 1 << 62):
                best[nxt] = ng
                nh = h + manh[t][bp] - manh[t][q]
                heappush(open_heap, (ng + nh, ng, nh, nxt, q))
    return -1


def main():
    in_dir = "/input"
    if os.path.isdir(in_dir) and os.listdir(in_dir):
        name = sorted(os.listdir(in_dir))[0]
        text = open(os.path.join(in_dir, name)).read()
        out_path = os.path.join("/output", name.rsplit(".", 1)[0] + ".out")
    else:
        text = sys.stdin.read()
        out_path = None
    nums = [int(x) for x in text.split()]
    pos = 0
    if not nums:
        return
    t = nums[pos]
    pos += 1
    out = []
    cache = {}
    for _ in range(t):
        k = nums[pos]
        pos += 1
        n = k * k
        board = tuple(nums[pos:pos + n])
        pos += n
        costs = [0] + nums[pos:pos + n - 1]
        pos += n - 1
        key = (k, board, tuple(costs))
        if key not in cache:
            cache[key] = solve_one(k, board, costs)
        out.append(str(cache[key]))
    result = "\n".join(out) + ("\n" if out else "")
    if out_path:
        os.makedirs("/output", exist_ok=True)
        with open(out_path, "w") as fh:
            fh.write(result)
    else:
        sys.stdout.write(result)


if __name__ == "__main__":
    main()
