"""NumPy reference of the multipliers and the multiply-accumulate units, in exact integers.

    python rtl/mult/ref.py        # self-check of the bounds stated below

Everything is int64. The widest value is the 40-bit accumulator, so nothing here can overflow.
"""
from __future__ import annotations

import numpy as np

MAX_ROW = 511       # terms: the longest row that cannot wrap an accumulator of AW + BW + 8 bits


def lo(bits: int) -> int:
    return -(1 << (bits - 1))


def hi(bits: int) -> int:
    return (1 << (bits - 1)) - 1


def product(a, b) -> np.ndarray:
    """a * b, element by element."""
    return np.asarray(a, np.int64) * np.asarray(b, np.int64)


def mac(a, b, clear) -> np.ndarray:
    """The accumulator after every term: acc[i] = (clear[i] ? 0 : acc[i-1]) + a[i] * b[i].
    clear[0] must be set. Rows longer than MAX_ROW are refused: the hardware could wrap on them."""
    p, clear = product(a, b), np.asarray(clear, bool)
    assert clear[0], "the first term must start a row"
    start = np.nonzero(clear)[0]
    assert np.diff(np.append(start, len(p))).max() <= MAX_ROW, "a row this long can wrap the accumulator"
    total = np.cumsum(p)
    before = np.concatenate([[0], total])[start]            # the running total just before each row
    return total - np.repeat(before, np.diff(np.append(start, len(p))))


def quantize_full_scale(x: np.ndarray, bits: int, block: int = 32) -> np.ndarray:
    """Floats [..., block k] -> integers of `bits` bits: per `block` values the largest magnitude maps
    to 2**(bits-1) - 1 and every value is rounded to nearest, halves away from zero. This is the rule
    of the Q8_0 quantizer of the lane (rtl/lane/ref.py quantize_q8_0) at another width."""
    x = np.asarray(x, np.float64)
    blk = x.reshape(x.shape[:-1] + (-1, block))
    top = np.abs(blk).max(-1, keepdims=True)
    v = np.where(top != 0, blk * (hi(bits) / np.where(top != 0, top, 1.0)), 0.0)
    return (np.sign(v) * np.floor(np.abs(v) + 0.5)).astype(np.int64).reshape(x.shape)


def fp16_significand(d: np.ndarray) -> np.ndarray:
    """The 11-bit significand of FP16 numbers, with its leading one: 1024 + the 10 fraction bits.
    Refuses zeros, subnormals, infinities and NaN, which have no leading one."""
    bits = np.asarray(d, "<f2").view("<u2").astype(np.int64)
    exponent = (bits >> 10) & 0x1F
    assert ((exponent > 0) & (exponent < 31)).all(), "not a normal FP16 number"
    return 1024 + (bits & 0x3FF)


def main() -> None:
    for aw, bw, cw in ((16, 16, 40), (16, 4, 28)):
        big = lo(aw) * lo(bw)                               # the largest product, +2**(aw+bw-2)
        assert big == 1 << (aw + bw - 2) and hi(aw + bw) >= big
        assert MAX_ROW * big <= hi(cw) < (MAX_ROW + 1) * big
        assert MAX_ROW * lo(aw) * hi(bw) >= lo(cw)
        print(f"{aw}x{bw} into {cw} bits: {MAX_ROW} terms of {big} reach {MAX_ROW * big}, the limit is {hi(cw)}; "
              f"{MAX_ROW + 1} terms would wrap")
    assert fp16_significand(np.array([1.0, 1.5, 0.0029296875], np.float16)).tolist() == [1024, 1536, 1536]
    assert quantize_full_scale(np.array([0.5, -1.0] + [0.0] * 30), 16).tolist()[:2] == [16384, -32767]


if __name__ == "__main__":
    main()
