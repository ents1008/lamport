"""Reproduce the dense prefill rate from operator timings alone.

Run with uv run --no-project --with duckdb==2.0.1 experiments/public_calibration/fp4_prefill.py
or append local copies of the Parquet and CSV files, in that order.
"""

from __future__ import annotations

import csv
import hashlib
import io
import sys
import tempfile
import urllib.request
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import median

import duckdb

AIC = "ai-dynamo/aiconfigurator/6cd6f9686ab7de6e8fb28171d6e350ee0aa4ed39"
AITER = "ROCm/aiter/41fa6c4f73b2a032132f5be384287a05b91197a8"
PARQUET = (
    f"{AIC}/aic-core/src/aiconfigurator_core/systems/data/b200_sxm/gemm/vllm/0.24.0/gemm_perf.parquet",
    "a7db5e469935d66ea94a6a1a6dd2e5c72eff17ffb8a5cb132a6a14c194b99461",
)
CSV = (
    f"{AITER}/aiter/configs/a4w4_blockscale_tuned_gemm.csv",
    "bd17274a30b00b394ed71affd78e7355a569b9128e780cc1fb132147bc4e777c",
)


def read(source: tuple[str, str], local: str | None) -> bytes:
    path, digest = source
    if local:
        raw = Path(local).read_bytes()
    else:
        with urllib.request.urlopen(f"https://raw.githubusercontent.com/{path}", timeout=60) as r:
            raw = r.read(1 << 20)
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"unexpected data for {path}")
    return raw


def nvfp4(path: Path) -> float:
    # The vLLM collector times a BF16-input linear forward in milliseconds.
    curves: dict[tuple[int, int], dict[int, float]] = defaultdict(dict)
    with duckdb.connect(config={"threads": 1}) as db:
        rows = db.execute(
            """SELECT m, n, k, latency FROM read_parquet(?)
               WHERE device = 'NVIDIA B200' AND framework = 'VLLM' AND version = '0.24.0'
                 AND op_name = 'gemm' AND gemm_dtype = 'nvfp4'
                 AND kernel_source = 'FlashInferCuteDslNvFp4LinearKernel'
                 AND m BETWEEN 512 AND 16384 AND k BETWEEN 2048 AND 16384
                 AND n BETWEEN 2048 AND 16384""",
            [str(path)],
        ).fetchall()
    for m, n, k, ms in rows:
        curves[m, k][n] = ms * 1e-3

    # Vary output width at fixed input shape to cancel N-independent input packing.
    peak = 9e15  # machines/b200x8-nvlink.yaml, dense FP4 FLOP/s
    pairs, grid = [], []
    for (m, k), times in curves.items():
        if k >= 4096:
            pairs.append(2 * m * k * 8192 / (times[16384] - times[8192]) / peak)
        # Sensitivity check on all widths and aligned M in the 2k-16k cube.
        if m >= 2048 and m % 256 == 0:
            slopes = [(times[j] - times[i]) / (j - i) for i, j in combinations(sorted(times), 2)]
            grid.append(2 * m * k / median(slopes) / peak)
    print(f"B200 NVFP4: {len(pairs)} pairs, median {median(pairs):.5f} of peak")
    print(f"All widths: {len(grid)} curves, median {median(grid):.5f} of peak")
    return round(median(pairs), 2)


def check_mxfp4(raw: bytes, rate: float) -> None:
    # AITER times already packed inputs. Its 256-CU gfx950 table gives no SKU.
    flops_per_s = []
    for row in csv.DictReader(io.StringIO(raw.decode())):
        m, n, k = (int(row[key]) for key in ("M", "N", "K"))
        if 512 <= m <= 16384 and 8192 <= n <= 16384 and 4096 <= k <= 16384:
            flops_per_s.append(2 * m * n * k / (float(row["us"]) * 1e-6))
    print(
        f"gfx950 MXFP4: {len(flops_per_s)} kernels, median {median(flops_per_s) / 1e15:.4f} PFLOP/s"
    )
    # Sensitivity to the two dense peaks in python/lamport/gpu_specs.py.
    for peak in (9.2275e15, 10.0663e15):
        for eff in (0.75, rate):
            errors = [abs(p / (peak * eff) - 1) for p in flops_per_s]
            print(f"{peak / 1e15:g} PFLOP/s at {eff:.2f}: median |time error| {median(errors):.2%}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        parquet = Path(tmp) / "gemm.parquet"
        parquet.write_bytes(read(PARQUET, sys.argv[1] if len(sys.argv) > 1 else None))
        check_mxfp4(read(CSV, sys.argv[2] if len(sys.argv) > 2 else None), nvfp4(parquet))
