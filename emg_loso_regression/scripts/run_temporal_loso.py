"""
scripts/run_temporal_loso.py
----------------------------
CLI fina do Protocolo LOSO Temporal Causal (Etapa 4) — delega toda a lógica de
treinamento e agregação para `TemporalLosoController` e `results_repository`.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import time

from emg_loso.controllers import (
    FoldEvaluationResult,
    LosoSummaryResult,
    run_temporal_fold,
)
from emg_loso.domain.entities import FoldPartition
from emg_loso.repositories import (
    NpzSubjectCacheRepository,
    export_results,
    load_fold_checkpoint,
    save_fold_checkpoint,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Runner LOSO Temporal Causal (Etapa 4)")
    p.add_argument("--cache-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "cache_hw_causal")
    p.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    p.add_argument("--models", nargs="+", default=["ridge_temporal", "biomlp_temporal"], choices=["ridge_temporal", "biomlp_temporal"])
    p.add_argument("--subjects", nargs="+", default=None)
    p.add_argument("--lags", type=int, nargs="+", default=[5, 10])
    p.add_argument("--output-ema", type=float, default=0.25)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--branch-units", type=int, default=24)
    p.add_argument("--fusion-units", type=int, default=64)
    p.add_argument("--ridge-alpha", type=float, default=10.0)
    p.add_argument("--per-subject-norm", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--single-fold-subject", type=str, default=None, help=argparse.SUPPRESS)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    repo = NpzSubjectCacheRepository(args.cache_dir)
    subjects = args.subjects if args.subjects is not None else repo.list_cached_subjects()
    lags = tuple(args.lags)

    if args.single_fold_subject is not None:
        model_key = args.models[0]
        target = args.single_fold_subject
        idx = subjects.index(target)
        part = FoldPartition(idx, target, tuple(s for s in subjects if s != target))
        fold_res = run_temporal_fold(
            repo, part, model_key, lags, args.output_ema,
            args.epochs, args.batch_size, args.branch_units, args.fusion_units, args.ridge_alpha,
            per_subject_norm=args.per_subject_norm,
        )
        ckpt = args.out_dir / "folds" / f"{model_key}_{target}.json"
        save_fold_checkpoint(ckpt, fold_res)
        print(
            f"[Fold {idx + 1:02d}/{len(subjects):02d} | {target}] "
            f"ZS R²={fold_res.zero_shot.mean_r2:+.3f} (RMSE={fold_res.zero_shot.mean_rmse_deg:.2f}°) -> "
            f"Pers R²={fold_res.personalized.mean_r2:+.3f} (RMSE={fold_res.personalized.mean_rmse_deg:.2f}°)"
        )
        return

    print(f"Executando LOSO Temporal (lags={lags}, out_ema={args.output_ema}) em {len(subjects)} sujeitos")
    script_path = str(Path(__file__).resolve())
    summaries: list[LosoSummaryResult] = []

    for model_key in args.models:
        t0 = time.perf_counter()
        print(f"\n{'=' * 70}\nModelo: {model_key}\n{'=' * 70}")
        fold_results: list[FoldEvaluationResult] = []
        for idx, target in enumerate(subjects):
            ckpt = args.out_dir / "folds" / f"{model_key}_{target}.json"
            if ckpt.exists() and not args.overwrite:
                fold_res = load_fold_checkpoint(ckpt)
                print(
                    f"[Fold {idx + 1:02d}/{len(subjects):02d} | {target}] (cache) "
                    f"ZS R²={fold_res.zero_shot.mean_r2:+.3f} (RMSE={fold_res.zero_shot.mean_rmse_deg:.2f}°) -> "
                    f"Pers R²={fold_res.personalized.mean_r2:+.3f} (RMSE={fold_res.personalized.mean_rmse_deg:.2f}°)"
                )
            else:
                cmd = [
                    sys.executable, script_path,
                    "--cache-dir", str(args.cache_dir),
                    "--out-dir", str(args.out_dir),
                    "--models", model_key,
                    "--subjects", *subjects,
                    "--lags", *(str(x) for x in lags),
                    "--output-ema", str(args.output_ema),
                    "--epochs", str(args.epochs),
                    "--batch-size", str(args.batch_size),
                    "--branch-units", str(args.branch_units),
                    "--fusion-units", str(args.fusion_units),
                    "--ridge-alpha", str(args.ridge_alpha),
                    *(["--per-subject-norm"] if args.per_subject_norm else []),
                    "--single-fold-subject", target,
                ]
                subprocess.run(cmd, check=True)
                fold_res = load_fold_checkpoint(ckpt)
            fold_results.append(fold_res)

        summary = LosoSummaryResult(model_name=fold_results[0].model_name, folds=tuple(fold_results))
        print("\n" + summary.format_summary())
        summaries.append(summary)
        print(f"Tempo total ({model_key}): {time.perf_counter() - t0:.1f}s")

    export_results(summaries, args.out_dir)


if __name__ == "__main__":
    main()
