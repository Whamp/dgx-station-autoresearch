"""Extract the production reduction entry and instruction ranges from nvcc PTX."""

import re
import struct
import sys
from pathlib import Path


def single(lines: list[str], pattern: str) -> int:
    regex = re.compile(pattern)
    hits = [i for i, line in enumerate(lines) if regex.fullmatch(line.strip())]
    if len(hits) != 1:
        raise ValueError(f"expected one match for {pattern!r}, found {len(hits)}")
    return hits[0]


def table_words(lines: list[str], name: str, size: int) -> list[int]:
    """Read little-endian words directly from nvcc's initialized global."""
    prefix = rf"\.global \.align \d+ \.b8 {name}\[{size}\] = "
    row = lines[single(lines, prefix + r"\{[0-9, ]+\};")]
    data = bytes(int(x) for x in row.split("{")[1].split("}")[0].split(","))
    if len(data) != size:
        raise ValueError(f"{name}: expected {size} bytes, got {len(data)}")
    return [word for (word,) in struct.iter_unpack("<I", data)]


def main(ptx: Path, dest: Path) -> None:
    lines = ptx.read_text().splitlines()
    header = [
        lines[single(lines, p)]
        for p in [r"\.version 8\.4", r"\.target sm_86", r"\.address_size 64"]
    ]
    grid = table_words(lines, "iq1s_grid_gpu", 8192)
    pairs = table_words(lines, "iq1_dot_lut", 65536)
    rows = [
        " ".join(map(str, [grid[i % 2048], *pairs[i * 4 : i * 4 + 4]]))
        for i in range(4096)
    ]
    (dest / "iq1-table.txt").write_text("\n".join(rows) + "\n")
    lut = lines[
        single(lines, r"\.global \.align 16 \.b8 iq1_dot_lut\[65536\] = \{[0-9, ]+\};")
    ]
    symbols = {
        "paired": "19gguf_moe_w13_kernelILi4ELb0ELb1",
        "gate": "19gguf_moe_w13_kernelILi4ELb0ELb0",
        "iq1dot": "19gguf_moe_w13_kernelILi4ELb0ELb0",
        "iq1code": "19gguf_moe_w13_kernelILi4ELb0ELb0",
        "verify": "26gguf_grouped_expert_kernelIL10DsGgufType4ELb0ELb0ELb1ELi6ELb1",
        "reduce": "25gguf_reduce_expert_routes",
    }
    for name, symbol in symbols.items():
        start = single(lines, rf"\.entry \w*{symbol}\w*\(")
        # Inline assembly can have nested braces. nvcc terminates an entry
        # with an unindented brace on its own line.
        body = lines[start : lines.index("}", start) + 1]
        if name in {"gate", "verify", "paired"}:
            (dest / f"{name}-whole.ptx").write_text(
                "\n".join([*header, lut, *body]) + "\n"
            )
        if name == "paired":
            continue
        if name == "reduce":
            result = body
        else:
            registers = [line for line in body if line.startswith("\t.reg ")]
            if name == "gate":
                first = single(body, r"shr.u32\s+%r84, %r1, 3;")
                last = single(body, r"sub.s32\s+%r573, %r88, %r90;")
                exits = []
            elif name == "iq1dot":
                first = single(body, r"shl.b32\s+%r133, %r109, 16;")
                last = single(body, r"fma.rn.ftz.f32\s+%f396, %f75, %f74, %f396;")
                exits = []
            elif name == "iq1code":
                first = single(body, r"shr.u32\s+%r124, %r122, %r11;")
                last = single(body, r"bfi.b32\s+%r128, %r127, %r125, 8, 3;")
                exits = []
            else:
                first = single(body, r"and.b32\s+%r116, %r26, 15;")
                last = single(body, r"cvt.u64.u32\s+%rd91, %r142;")
                branch = body[single(body, r"@%p24 bra\s+\$L\w+;")]
                exits = [branch.split()[-1].removesuffix(";") + ":"]
            result = [
                f".entry {name}()",
                "{",
                *registers,
                *body[first : last + 1],
                *exits,
                "ret;",
                "}",
            ]
        (dest / f"{name}.ptx").write_text("\n".join(header + result) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
