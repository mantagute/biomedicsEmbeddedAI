"""
scripts/benchmark_ps_extraction.py
----------------------------------
Benchmark em modo streaming (N=1 janela de 150 ms = (1, 308, 128)) para medir
o custo real no PS (ARM Cortex-A9 ou host) da extração de features:
  - Linha A: TD_CLASSIC_384 (RMS, MAV, WL)
  - Linha B: MLD_BFM_96 (Sigma, Phi, Omega — Molinari & Elias, 2026)
"""
from __future__ import annotations

import argparse
import platform
import time

import numpy as np

from emg_loso.domain.ports import FeatureExtractorPort
from emg_loso.domain.signal.features import TimeDomainFeatureExtractor
from emg_loso.domain.signal.mld_bfm import MldBfmFeatureExtractor

def bench_extractor(
    name: str,
    extractor: FeatureExtractorPort,
    window: np.ndarray,
    n_warmup: int,
    n_iters: int,
) -> dict[str, float]:
    """Mede latência por janela em microssegundos (mean, p50, p95, max)."""
    for _ in range(n_warmup):
        _ = extractor.extract(window)

    times_us = np.empty(n_iters, dtype=np.float64)
    for i in range(n_iters):
        t0 = time.perf_counter()
        out = extractor.extract(window)
        times_us[i] = (time.perf_counter() - t0) * 1e6

    return {
        "name": name,
        "n_features": int(out.shape[1]),
        "mean_us": float(np.mean(times_us)),
        "p50_us": float(np.percentile(times_us, 50)),
        "p95_us": float(np.percentile(times_us, 95)),
        "max_us": float(np.max(times_us)),
    }

def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark streaming (N=1) de extração PS.")
    parser.add_argument("--window-samples", type=int, default=308)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    args = parser.parse_args()

    rng = np.random.default_rng(42)
    window = rng.standard_normal((1, args.window_samples, 128)).astype(np.float32)

    print(f"Host: {platform.machine()} | Python: {platform.python_version()} | NumPy: {np.__version__}")
    print(f"Streaming window: {window.shape} | warmup={args.warmup} | iters={args.iters}")
    print("=" * 78)

    td = bench_extractor(
        "Linha A (TD_CLASSIC_384)", TimeDomainFeatureExtractor(normalize_wl=True),
        window, args.warmup, args.iters,
    )
    mld = bench_extractor(
        "Linha B (MLD_BFM_96)    ", MldBfmFeatureExtractor(),
        window, args.warmup, args.iters,
    )

    for r in (td, mld):
        print(
            f"{r['name']} | feat={r['n_features']:3d} | "
            f"mean={r['mean_us']:8.1f} us | p50={r['p50_us']:8.1f} us | "
            f"p95={r['p95_us']:8.1f} us | max={r['max_us']:8.1f} us"
        )

    ratio = mld["mean_us"] / td["mean_us"]
    print("=" * 78)
    print(f"Razão PS (MLD_BFM_96 / TD_CLASSIC_384): {ratio:.2f}x")


if __name__ == "__main__":
    main()