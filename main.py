"""Lights Out Blitz — fewest presses to switch off every light, or -1.

make.fun contest entry. Python 3.13, standard library only, no network.

Contract: one test per run. Reads the batch from the single /input/<id>.in
(id discovered by listing the input dir; MAKEFUN_INPUT_DIR overrides /input,
MAKEFUN_OUTPUT_DIR overrides /output, per the kit's local-driver rules) and
writes one plain-decimal integer per board, in input order, to
/output/<id>.out: the fewest presses that turn every light off (0 when the
board is already dark), or -1 when no press set does.

Method: one equation per cell over GF(2) (press toggles its cell and the four
in-bounds orthogonal neighbours), held as an integer bitmask row with the RHS
in bit n. Gauss-Jordan elimination to reduced row echelon form; a zero row
with RHS 1 means impossible. The solution set is then an affine space: a
particular solution plus one nullspace vector per free column. Fewest presses
= smallest Hamming weight in that space, found by Gray-code enumeration of
all 2^k combinations (k = nullity, small for every board within the brief's
bounds: at most 12 by 12).

Run as the grader runs it: python3 -P -s main.py
"""

import os


def solve_board(rows, H, W):
    """rows: H strings of W chars ('0'/'1'). Return fewest presses or -1."""
    n = H * W
    # Equation per cell: coefficient bitmask of presses (bits 0..n-1, variable
    # v = r*W + c) plus the light bit in position n (RHS).
    eqs = [0] * n
    last = H - 1
    for r in range(H):
        base = r * W
        row = rows[r]
        for c in range(W):
            v = base + c
            m = 1 << v
            if r:
                m |= 1 << (v - W)
            if r < last:
                m |= 1 << (v + W)
            if c:
                m |= 1 << (v - 1)
            if c < W - 1:
                m |= 1 << (v + 1)
            if row[c] == "1":
                m |= 1 << n
            eqs[v] = m

    # Gauss-Jordan to RREF over GF(2).
    pivot_cols = []
    r = 0
    for col in range(n):
        cb = 1 << col
        p = -1
        for i in range(r, n):
            if eqs[i] & cb:
                p = i
                break
        if p < 0:
            continue
        if p != r:
            eqs[r], eqs[p] = eqs[p], eqs[r]
        pr = eqs[r]
        r += 1
        pivot_cols.append(col)
        for i in range(n):
            if i != r - 1 and eqs[i] & cb:
                eqs[i] ^= pr

    # Inconsistent: a zero-coefficient row with RHS 1.
    rhs = 1 << n
    for i in range(r, n):
        if eqs[i] & rhs:
            return -1

    # Particular solution (free variables 0) and nullspace basis (one vector
    # per free column).
    pivots = set(pivot_cols)
    X0 = 0
    for i, c in enumerate(pivot_cols):
        if eqs[i] & rhs:
            X0 |= 1 << c
    nulls = []
    for f in range(n):
        if f in pivots:
            continue
        bf = 1 << f
        v = bf
        for i, c in enumerate(pivot_cols):
            if eqs[i] & bf:
                v |= 1 << c
        nulls.append(v)

    # Fewest presses = minimum Hamming weight over the affine space, by
    # Gray-code enumeration (each step flips one nullspace vector in/out).
    best = X0.bit_count()
    cur = X0
    for mask in range(1, 1 << len(nulls)):
        cur ^= nulls[(mask & -mask).bit_length() - 1]
        p = cur.bit_count()
        if p < best:
            best = p
    return best


def main():
    indir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        os.makedirs(outdir, exist_ok=True)
    except FileExistsError:
        pass
    names = os.listdir(indir)
    cases = [x for x in names if x.endswith(".in")] or names
    for name in sorted(cases):
        with open(os.path.join(indir, name), "rb") as f:
            toks = f.read().decode().split()
        pos = 0
        T = int(toks[pos])
        pos += 1
        out = []
        for _ in range(T):
            H = int(toks[pos])
            W = int(toks[pos + 1])
            pos += 2
            rows = toks[pos:pos + H]
            pos += H
            out.append(solve_board(rows, H, W))
        oid = name[:-3] if name.endswith(".in") else name
        with open(os.path.join(outdir, oid + ".out"), "wb") as f:
            f.write(("\n".join(map(str, out)) + "\n").encode())


if __name__ == "__main__":
    main()