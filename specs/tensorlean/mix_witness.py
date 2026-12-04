"""Prepare the two installed Mix-128G matrices and an independent BF16 oracle."""

import hashlib
import struct
import sys
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

MODEL = Path("models/deepseek-4.1-flash-1017")


def copy_expert(work: Path, expert: int) -> None:
    if not MODEL.is_symlink():
        raise ValueError("expected the installed Maya model symlink")
    records = [
        line.split()
        for line in (MODEL / "maya-ds4/tensors.txt").read_text().splitlines()
        if line
    ]
    shards = {r[1]: MODEL / r[2] for r in records if r[0] == "file"}
    tensors = {r[1]: r[2:] for r in records if r[0] == "t"}
    for projection in ("w1", "w3"):
        name = f"layers.0.ffn.experts.{expert}.{projection}.weight"
        kind, shard, offset, length, rows, cols = tensors[name]
        if (kind, rows, cols, length) != ("IQ1_S", "2304", "5120", "2304000"):
            raise ValueError(f"{name}: expected the Mix-128G IQ1_S matrix")
        with shards[shard].open("rb") as source:
            source.seek(int(offset))
            matrix = source.read(int(length))
        if len(matrix) != int(length):
            raise ValueError(f"{name}: incomplete matrix")
        (work / projection).write_bytes(matrix)
        print(name, hashlib.sha256(matrix).hexdigest())


def prepare(work: Path) -> None:
    copy_expert(work, 0)
    grid = (work / "iq1-table.txt").read_text().splitlines()
    dots = []
    for projection in ("w1", "w3"):
        matrix = (work / projection).read_bytes()
        # Input coordinates 0, 1 and 2 use three digits of the first code.
        header = int.from_bytes(matrix[34:36], "little")
        index = matrix[2] | ((header & 7) << 8)
        word = int(grid[index].split()[0])
        scale = Fraction(struct.unpack_from("<e", matrix)[0]) * (
            1 + 2 * ((header >> 12) & 7)
        )
        delta = Fraction(-1 if header & 0x8000 else 1, 8)
        coefficients = [
            scale * (((word >> (8 * j)) & 15) - 1 + delta) for j in range(3)
        ]
        if coefficients[0] != coefficients[2] or not coefficients[1]:
            raise ValueError(f"{projection}: selected cancellation no longer applies")
        dots.append(coefficients[1] / 2**26)
        print(projection, *coefficients)
    with localcontext() as context:
        context.prec = 70
        gate, up = (Decimal(x.numerator) / x.denominator for x in dots)
        value = gate * up / (1 + (-gate).exp())
        # Compare the high-precision oracle with the midpoints of the two
        # adjacent BF16 intervals to rule out double rounding for this value.
        bits = int.from_bytes(struct.pack(">f", abs(value)), "big")
        code = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
        neighbors = [
            Decimal.from_float(struct.unpack(">f", struct.pack(">I", i << 16))[0])
            for i in (code - 1, code, code + 1)
        ]
        lower, upper = ((x + y) / 2 for x, y in pairwise(neighbors))
        if not lower < abs(value) < upper:
            raise ValueError("ambiguous BF16 rounding")
        expected = code | (0x8000 if value < 0 else 0)
        (work / "mix-bits").write_text(str(expected))
        print(f"row 0 exact-arithmetic oracle {value} rounds to BF16 0x{expected:04x}")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
