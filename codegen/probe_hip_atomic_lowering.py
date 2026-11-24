#!/usr/bin/env python3
# MIT License
#
# Copyright (c) 2026 Advanced Micro Devices, Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Probe how the AMDGPU backend lowers fetch_max / fetch_min per target and scope.

libhipcxx wraps every __hip_atomic_fetch_* call in
[[clang::atomic(fine_grained_memory, remote_memory)]]. The backend then picks,
per target and scope, either the native instruction or a compare-and-swap (CAS)
loop. The backend's loop issues a cmpswap on every iteration, even when the
stored value already satisfies max/min, so libhipcxx uses its own CAS loop (which
only exchanges when the value changes) where, and only where, the backend would
emit a CAS loop.

No macro or builtin exposes that backend decision, so this script derives it
from the ISA: it compiles one tiny function per (type, scope, op) for each
target and checks whether the function contains a cmpswap.

The result is committed in codegen/generators/hip_atomic_lowering.txt and read
by the HIP atomics generator (hip_intrinsics.h). Typical use:

  # Re-probe the default targets plus the ones given, rewrite the table:
  probe_hip_atomic_lowering.py --arch gfx1172

  # Verify the committed table against the installed compiler (no writes):
  probe_hip_atomic_lowering.py --check

then regenerate the header (target libcudacxx.atomics.codegen.hip.install, or
libcudacxx.atomics.codegen.hip.update to do both steps).
"""

import argparse
import concurrent.futures
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_TABLE = SCRIPT_DIR / "generators" / "hip_atomic_lowering.txt"

# Scope names as they appear in the table, mapped to the HIP memory scope.
SCOPES: Dict[str, str] = {
    "block": "__HIP_MEMORY_SCOPE_WORKGROUP",
    "device": "__HIP_MEMORY_SCOPE_AGENT",
    "system": "__HIP_MEMORY_SCOPE_SYSTEM",
}

# The native builtin is used for these value types. 8- and 16-bit types go
# through the 32-bit proxy word (types/small.h), so they are not probed.
# Signed and unsigned integers of one width share a class, and a class counts
# as CAS as soon as one of its types is lowered to a CAS loop. The widths are
# separate classes because the backend can treat them differently (for example
# gfx942 has a native 64-bit fmax but no 32-bit one).
TYPE_CLASSES: Dict[str, Dict[str, str]] = {
    "i32": {"i32": "int", "u32": "unsigned int"},
    "i64": {"i64": "long long", "u64": "unsigned long long"},
    "f32": {"f32": "float"},
    "f64": {"f64": "double"},
}

OPS = ("max", "min")

# Targets probed by default: the AMDGPU targets TheRock builds, plus the
# gfx117X and gfx125X parts. Targets already in the table are always
# re-probed, so this list only has to name new ones.
DEFAULT_ARCHS: Tuple[str, ...] = (
    "gfx900",
    "gfx906",
    "gfx908",
    "gfx90a",
    "gfx90c",
    "gfx942",
    "gfx950",
    "gfx1010",
    "gfx1011",
    "gfx1012",
    "gfx1030",
    "gfx1031",
    "gfx1032",
    "gfx1033",
    "gfx1034",
    "gfx1035",
    "gfx1036",
    "gfx1100",
    "gfx1101",
    "gfx1102",
    "gfx1103",
    "gfx1150",
    "gfx1151",
    "gfx1152",
    "gfx1153",
    "gfx1170",
    "gfx1171",
    "gfx1172",
    "gfx1200",
    "gfx1201",
    "gfx1250",
    "gfx1251",
)

# A function that holds one of these is the native instruction; one that holds
# a cmpswap is the CAS loop.
CAS_RE = re.compile(r"\b(?:flat|global|buffer)_atomic_cmpswap")
NATIVE_RE = re.compile(r"\b(?:flat|global|buffer)_atomic_(?:[su]?max|[su]?min|[fs]?max|[fs]?min)")

# arch -> {(class, scope): "native" | "cas"}
Table = Dict[str, Dict[Tuple[str, str], str]]


def find_compiler(explicit: Optional[str]) -> str:
    candidates = [explicit, os.environ.get("HIPCC")]
    rocm = os.environ.get("ROCM_PATH", "/opt/rocm")
    candidates += [shutil.which("hipcc"), str(Path(rocm) / "bin" / "hipcc")]
    for candidate in candidates:
        if candidate and (Path(candidate).is_file() or shutil.which(candidate)):
            return candidate
    sys.exit("probe_hip_atomic_lowering: no HIP compiler found; pass --compiler or set HIPCC")


def probe_source() -> str:
    """One noinline function per (type, scope, op), each called from a kernel.

    The pointer parameter is a plain T*, so the backend cannot assume an
    address space and the probe sees the same flat-pointer lowering library
    users get.
    """
    lines = ["#include <hip/hip_runtime.h>", ""]
    for cls, types in TYPE_CLASSES.items():
        for tag, ctype in types.items():
            for scope, macro in SCOPES.items():
                for op in OPS:
                    name = f"probe_{cls}_{tag}_{scope}_{op}"
                    lines.append(
                        f'extern "C" __attribute__((noinline)) __device__ {ctype} {name}({ctype}* p, {ctype} v) {{\n'
                        f"  [[clang::atomic(fine_grained_memory, remote_memory)]] {{\n"
                        f"    return __hip_atomic_fetch_{op}(p, v, __ATOMIC_RELAXED, {macro});\n"
                        f"  }}\n"
                        f"}}\n"
                        f'extern "C" __global__ void k_{name}({ctype}* p, {ctype} v, {ctype}* o) {{ *o = {name}(p, v); }}'
                    )
    return "\n".join(lines) + "\n"


def function_bodies(isa: str) -> Dict[str, str]:
    """Split compiler assembly into {label: text up to .Lfunc_end}."""
    bodies: Dict[str, str] = {}
    current: Optional[str] = None
    chunk: List[str] = []
    for line in isa.splitlines():
        if line.startswith(".Lfunc_end"):
            if current is not None:
                bodies[current] = "\n".join(chunk)
            current, chunk = None, []
            continue
        match = re.match(r"^([A-Za-z_][A-Za-z0-9_$.]*):", line)
        if match and not match.group(1).startswith((".L", "BB")):
            current, chunk = match.group(1), []
            continue
        if current is not None:
            chunk.append(line)
    return bodies


def probe_arch(compiler: str, arch: str, source_path: Path, tmpdir: Path) -> Tuple[str, Optional[Dict[Tuple[str, str], str]], str]:
    """Return (arch, lowering or None if the compiler rejects the arch, message)."""
    out = tmpdir / f"{arch}.s"
    cmd = [compiler, "-O2", f"--offload-arch={arch}", "--cuda-device-only", "-S", "-x", "hip", str(source_path), "-o", str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return arch, None, proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "compile failed"
    bodies = function_bodies(out.read_text())
    result: Dict[Tuple[str, str], str] = {}
    for cls, types in TYPE_CLASSES.items():
        for scope in SCOPES:
            kinds = set()
            for tag in types:
                for op in OPS:
                    name = f"probe_{cls}_{tag}_{scope}_{op}"
                    body = bodies.get(name)
                    if body is None:
                        return arch, None, f"{name} missing from the assembly (inlined or dropped)"
                    if CAS_RE.search(body):
                        kinds.add("cas")
                    elif NATIVE_RE.search(body):
                        kinds.add("native")
                    else:
                        return arch, None, f"{name} has neither a native atomic nor a cmpswap"
            result[(cls, scope)] = "cas" if "cas" in kinds else "native"
    return arch, result, ""


def read_table(path: Path) -> Table:
    return parse_table(path.read_text(), str(path)) if path.is_file() else {}


def parse_table(text: str, path: str) -> Table:
    table: Table = {}
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        fields = line.split()
        # <arch> <class>:<block>,<device>,<system> for every class
        arch, columns = fields[0], fields[1:]
        entry: Dict[Tuple[str, str], str] = {}
        for column in columns:
            cls, _, values = column.partition(":")
            vals = values.split(",")
            if cls not in TYPE_CLASSES or len(vals) != len(SCOPES):
                sys.exit(f"{path}: malformed column {column!r} for {arch}")
            for scope, val in zip(SCOPES, vals):
                if val not in ("native", "cas"):
                    sys.exit(f"{path}: bad value {val!r} for {arch}")
                entry[(cls, scope)] = val
        if len(entry) != len(TYPE_CLASSES) * len(SCOPES):
            sys.exit(f"{path}: {arch} does not list every type class")
        table[arch] = entry
    return table


def arch_sort_key(arch: str) -> Tuple[int, str]:
    digits = re.sub(r"\D", "", arch)
    return (int(digits, 16) if digits else 0, arch)


def render_table(table: Table, compiler_version: str) -> str:
    header = f"""\
# MIT License
#
# Copyright (c) 2026 Advanced Micro Devices, Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
#
# How the AMDGPU backend lowers fetch_max / fetch_min, per target and scope,
# inside [[clang::atomic(fine_grained_memory, remote_memory)]]:
#   native  the target's atomic max/min instruction
#   cas     a compare-and-swap loop (a cmpswap on every iteration)
# Type classes: i32 (int, unsigned), i64 (long long, unsigned long long),
# f32 (float) and f64 (double); a class is 'cas' if any of its types is
# lowered to a CAS loop. libhipcxx uses its own CAS loop instead of the builtin
# for 'cas' entries. Targets that are not listed use the builtin.
#
# GENERATED by codegen/probe_hip_atomic_lowering.py -- do not edit by hand.
# Probed with: {compiler_version}
#
# arch  <class>:<block>,<device>,<system> for every class
"""
    rows = []
    for arch in sorted(table, key=arch_sort_key):
        entry = table[arch]
        columns = " ".join(f"{cls}:" + ",".join(entry[(cls, scope)] for scope in SCOPES) for cls in TYPE_CLASSES)
        rows.append(f"{arch} {columns}")
    return header + "\n".join(rows) + "\n"


def compiler_version(compiler: str) -> str:
    proc = subprocess.run([compiler, "--version"], capture_output=True, text=True)
    text = proc.stdout.splitlines()
    hip = next((line for line in text if line.startswith("HIP version")), "")
    clang = next((line for line in text if "clang version" in line), "")
    clang = re.sub(r"\s*\(https?://[^)]*\)", "", clang)
    return "; ".join(part for part in (hip, clang) if part) or compiler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--arch", action="append", default=[], metavar="GFX", help="probe this target in addition to the defaults (repeatable)")
    parser.add_argument("--only", action="append", default=[], metavar="GFX", help="probe only these targets (repeatable)")
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE, help=f"table file (default: {DEFAULT_TABLE})")
    parser.add_argument("--compiler", help="HIP compiler (default: $HIPCC, hipcc on PATH, $ROCM_PATH/bin/hipcc)")
    parser.add_argument("--check", action="store_true", help="do not write; fail if the table does not match the compiler")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="parallel compiler invocations")
    args = parser.parse_args()

    compiler = find_compiler(args.compiler)
    existing = read_table(args.table)

    if args.only:
        archs = sorted(set(args.only), key=arch_sort_key)
    elif args.check:
        archs = sorted(existing, key=arch_sort_key)
    else:
        archs = sorted(set(existing) | set(DEFAULT_ARCHS) | set(args.arch), key=arch_sort_key)

    probed: Table = {}
    skipped: Dict[str, str] = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        source_path = tmpdir / "probe.hip"
        source_path.write_text(probe_source())
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(args.jobs, 1)) as pool:
            futures = [pool.submit(probe_arch, compiler, arch, source_path, tmpdir) for arch in archs]
            for future in futures:
                arch, result, message = future.result()
                if result is None:
                    skipped[arch] = message
                else:
                    probed[arch] = result

    for arch, message in skipped.items():
        print(f"warning: {arch} not probed: {message}", file=sys.stderr)

    if args.check:
        stale = [a for a in probed if existing.get(a) != probed[a]]
        for arch in stale:
            changed = [f"{c}/{s}: {existing[arch][(c, s)]} -> {probed[arch][(c, s)]}" for (c, s) in probed[arch] if existing[arch][(c, s)] != probed[arch][(c, s)]]
            print(f"{arch}: table is out of date ({', '.join(changed)})", file=sys.stderr)
        if stale:
            print("Re-run probe_hip_atomic_lowering.py without --check and regenerate atomic_hip_generated.h.", file=sys.stderr)
            return 1
        print(f"hip atomic lowering table matches the compiler for {len(probed)} target(s); {len(skipped)} skipped")
        return 0

    # Keep entries for targets this compiler cannot probe instead of dropping them.
    merged = dict(existing)
    merged.update(probed)
    new_text = render_table(merged, compiler_version(compiler))
    old_text = args.table.read_text() if args.table.is_file() else ""
    # Keep the file byte-stable when nothing but the compiler banner changed.
    def without_banner(text: str) -> str:
        return "\n".join(line for line in text.splitlines() if not line.startswith("# Probed with:"))

    if old_text and without_banner(old_text) == without_banner(new_text):
        print(f"{args.table}: up to date ({len(merged)} targets)")
        return 0
    args.table.write_text(new_text)
    print(f"wrote {args.table} ({len(merged)} targets)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
