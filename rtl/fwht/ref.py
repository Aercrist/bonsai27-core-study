"""NumPy reference of the Walsh-Hadamard unit: the explicit Sylvester matrix, in exact integers.

    python rtl/fwht/ref.py        # works out the output order of the constant-geometry iteration

Everything is int64. The largest value is N * 2**15 = 2**25 at N = 1024, so nothing can overflow.
"""
from __future__ import annotations

import numpy as np

XW = 16                     # input width of the unit
SIZES = (64, 256, 1024)     # the sizes that are built


def log2(n: int) -> int:
    assert n > 1 and n & (n - 1) == 0, "N must be a power of two"
    return n.bit_length() - 1


def width(n: int) -> int:
    """Bits of a register and of an output: XW + log2(N)."""
    return XW + log2(n)


def hadamard(n: int) -> np.ndarray:
    """Sylvester's matrix: H_1 = [1], H_2n = [[H_n, H_n], [H_n, -H_n]]. int64 [n, n], entries +1 and -1."""
    h = np.ones((1, 1), np.int64)
    for _ in range(log2(n)):
        h = np.block([[h, h], [h, -h]])
    return h


def transform(x: np.ndarray) -> np.ndarray:
    """y = H_N x for every row of x: int [..., N] -> int64 [..., N]. Not normalized."""
    x = np.asarray(x, np.int64)
    return x @ hadamard(x.shape[-1])        # H is symmetric


def constant_geometry_pass(r: np.ndarray) -> np.ndarray:
    """One pass of the unit: out[i] = r[2i] + r[2i+1], out[i + N/2] = r[2i] - r[2i+1]."""
    r = np.asarray(r, np.int64)
    return np.concatenate([r[..., 0::2] + r[..., 1::2], r[..., 0::2] - r[..., 1::2]], axis=-1)


def constant_geometry(x: np.ndarray, passes: int | None = None) -> np.ndarray:
    """The registers of the unit after `passes` passes (default log2(N): the finished transform)."""
    r = np.asarray(x, np.int64)
    for _ in range(log2(r.shape[-1]) if passes is None else passes):
        r = constant_geometry_pass(r)
    return r


def output_order(n: int) -> np.ndarray:
    """order[k] = the row of the Sylvester matrix that output k of the iteration computes.
    Found by running the iteration on the N unit vectors; asserts that it is a permutation."""
    m = constant_geometry(np.eye(n, dtype=np.int64)).T        # m[k, j]: the weight of input j in output k
    h = hadamard(n)
    key = {row.tobytes(): i for i, row in enumerate(h)}
    order = np.array([key[row.tobytes()] for row in m])
    assert sorted(order.tolist()) == list(range(n))
    return order


def main() -> None:
    for n in (2, 4, 8, *SIZES):
        order = output_order(n)
        natural = bool((order == np.arange(n)).all())
        h = hadamard(n)
        assert (h @ h == n * np.eye(n, dtype=np.int64)).all() and (h == h.T).all()
        worst = constant_geometry(np.full(n, -(1 << (XW - 1))))
        assert worst[0] == -(1 << (width(n) - 1)) and not worst[1:].any()
        print(f"N = {n:4d}: output order is {'natural (Hadamard) order' if natural else 'a permutation: ' + str(order.tolist())}; "
              f"{n} inputs of -2**{XW - 1} give y[0] = {worst[0]} = -2**{width(n) - 1}, the most negative value of {width(n)} bits")


if __name__ == "__main__":
    main()
