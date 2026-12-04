"""Check the bounded SwiGLU theorem on dense BF16 inputs and real Mix-128G weights."""

import hashlib
import math
import random
import struct
import sys
from pathlib import Path

from mix_witness import copy_expert

WIDTH = 5120
ROWS = 2304
TOP_K = 6
BATCH = 6


def project(
    matrix: bytes, grid: list[int], coordinates: list[int]
) -> tuple[list[int], int]:
    """Return the exact dots and largest sum of absolute products in units of 2^-27.

    FP16 scales are integer multiples of 2^-24. Ternary values with the
    IQ1_S offset are integer multiples of 1/8.
    """
    digits = [
        tuple(((word >> (8 * (j % 4) + 4 * (j // 4))) & 15) - 1 for j in range(8))
        for word in grid
    ]
    quants = [
        tuple(8 * d + delta for d in entry) for delta in (1, -1) for entry in digits
    ]
    if len(matrix) != ROWS * (WIDTH // 256) * 50 or len(grid) != 2048:
        raise ValueError("unexpected IQ1_S shape")
    groups = [coordinates[i : i + 8] for i in range(0, WIDTH, 8)]
    dot = []
    max_mass = 0
    for row in range(ROWS):
        total = mass = 0
        for block in range(WIDTH // 256):
            off = (row * (WIDTH // 256) + block) * 50
            scale = int(struct.unpack_from("<e", matrix, off)[0] * 2**24)
            headers = struct.unpack_from("<8H", matrix, off + 34)
            for lane in range(32):
                header = headers[lane // 4]
                code = matrix[off + 2 + lane] + (
                    ((header >> (3 * (lane % 4))) & 7) << 8
                )
                index = code + (header >> 15) * 2048
                factor = scale * (1 + 2 * ((header >> 12) & 7))
                products = [
                    a * b
                    for a, b in zip(
                        quants[index], groups[32 * block + lane], strict=True
                    )
                ]
                total += factor * sum(products)
                mass += abs(factor) * sum(map(abs, products))
        dot.append(total)
        max_mass = max(max_mass, mass)
    return dot, max_mass


def decode_bf16(bits: int) -> float:
    return struct.unpack(">f", struct.pack(">I", bits << 16))[0]


def prepare(work: Path, captured: bool) -> None:
    grid = [
        int(line.split()[0])
        for line in (work / "iq1-table.txt").read_text().splitlines()[:2048]
    ]
    if captured:
        copy_expert(work, 142)
        fixture = Path(__file__).parent / "fixtures/mix-layer0-expert142.bf16"
        values = [
            decode_bf16(b) for (b,) in struct.iter_unpack("<H", fixture.read_bytes())
        ]
        if len(values) != WIDTH:
            raise ValueError("incomplete captured activation")
        denominator = max(v.as_integer_ratio()[1] for v in values)
        coordinates = [int(v * denominator) for v in values]
    else:
        copy_expert(work, 0)
        rng = random.Random(3090)
        coordinates = [rng.choice((-1, 1)) for _ in range(WIDTH)]
        denominator = 1
    gate, gate_mass = project((work / "w1").read_bytes(), grid, coordinates)
    up, up_mass = project((work / "w3").read_bytes(), grid, coordinates)
    max_mass = max(gate_mass, up_mass) * 2.0**-27
    if captured:
        factors = [1 / denominator] * BATCH
    else:
        step = 2.0 ** math.floor(math.log2(min(192.0, 32.0 / max_mass) / BATCH))
        factors = [step * (i + 1) for i in range(BATCH)]
    inputs = bytearray()
    oracle = bytearray()
    max_coordinate = max(map(abs, coordinates))
    for amplitude in factors:
        numerator, divisor = amplitude.as_integer_ratio()
        if (
            max(gate_mass, up_mass) * numerator > 32 * divisor * 2**27
            or max_coordinate * numerator > 192 * divisor
        ):
            raise ValueError("input outside the proved domain")
        for value in coordinates:
            bits = struct.unpack(">I", struct.pack(">f", value * amplitude))[0]
            if bits & 0xFFFF:
                raise ValueError("activation is not exactly BF16")
            inputs.extend(struct.pack("<H", bits >> 16))
        for g, u in zip(gate, up, strict=True):
            gval = min(10.0, g * 2.0**-27 * amplitude)
            uval = max(-10.0, min(10.0, u * 2.0**-27 * amplitude))
            oracle.extend(struct.pack("<d", gval * uval / (1 + math.exp(-gval))))
    (work / "bounded-input.bf16").write_bytes(inputs)
    (work / "bounded-oracle.f64").write_bytes(oracle)
    print(
        f"max |x|={max_coordinate * max(factors):.9g}, "
        f"max gate S={gate_mass * 2.0**-27 * max(factors):.9g}, "
        f"max up S={up_mass * 2.0**-27 * max(factors):.9g}"
    )


def check(work: Path) -> None:
    reference = [
        v[0]
        for v in struct.iter_unpack("<d", (work / "bounded-oracle.f64").read_bytes())
    ]
    for name, batch in (("decode", 1), ("grouped", BATCH)):
        data = (work / f"bounded-{name}.bf16").read_bytes()
        if len(data) != 2 * batch * TOP_K * ROWS or len(reference) != BATCH * ROWS:
            raise ValueError(f"{name}: incomplete result")
        maximum = 0.0
        for i, (bits,) in enumerate(struct.iter_unpack("<H", data)):
            value = decode_bf16(bits)
            target = reference[(i // (TOP_K * ROWS)) * ROWS + i % ROWS]
            error = abs(value - target)
            # The first ceiling checks the theorem. The second also detects
            # missing, swapped and zero outputs in this small-magnitude fixture.
            if not error <= min(0.45, 0.0008 + 0.004 * abs(target)):
                raise ValueError(f"{name} cell {i}: got {value}, expected {target}")
            maximum = max(maximum, error)
        print(
            f"bounded {name} cells={len(data) // 2} max_abs_error={maximum:.12g} "
            f"first_route_sha256={hashlib.sha256(data[: 2 * ROWS]).hexdigest()}"
        )


if __name__ == "__main__":
    action, directory = sys.argv[1:]
    if action == "check":
        check(Path(directory))
    elif action in ("dense", "captured"):
        prepare(Path(directory), captured=action == "captured")
    else:
        raise SystemExit("expected dense, captured or check")
