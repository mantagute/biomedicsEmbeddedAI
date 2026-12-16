"""
scripts/build_feature_cache.py
------------------------------
CLI fina (Composition Root) para extrair e persistir o cache `.npz` por sujeito
a partir dos CSVs brutos (SSD externo), plugando qualquer `FeatureExtractorPort`.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

from emg_loso.domain.entities import SignalProcessingConfig
from emg_loso.domain.enums import FeatureSet
from emg_loso.domain.ports import FeatureExtractorPort
from emg_loso.domain.signal.features import TimeDomainFeatureExtractor
from emg_loso.domain.signal.mld_bfm import MldBfmFeatureExtractor
from emg_loso.repositories.cache_repository import (
    NpzSubjectCacheRepository,
    ensure_subjects_cached,
)

def build_extractor(feature_set: FeatureSet) -> FeatureExtractorPort:
    """Fábrica simples que instancia o extrator correspondente ao `FeatureSet`."""
    if feature_set == FeatureSet.MLD_BFM_96:
        return MldBfmFeatureExtractor()
    if feature_set == FeatureSet.TD_CLASSIC_384:
        return TimeDomainFeatureExtractor(normalize_wl=True)
    raise ValueError(f"FeatureSet não suportado: {feature_set}")

def discover_subjects_on_disk(raw_data_root: Path) -> list[str]:
    """Lista todas as pastas `SubXXX` disponíveis na raiz dos CSVs brutos."""
    if not raw_data_root.exists():
        raise FileNotFoundError(f"Diretório de CSVs brutos não encontrado: {raw_data_root}")
    return sorted(p.name for p in raw_data_root.iterdir() if p.is_dir() and p.name.startswith("Sub"))

def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Constrói cache `.npz` por sujeito a partir dos CSVs brutos (Linha A ou Linha B)."
    )
    parser.add_argument(
        "--raw-data-root",
        type=Path,
        required=True,
        help="Pasta raiz contendo Sub001..Sub021 no SSD externo.",
    )
    parser.add_argument(
        "--feature-set",
        type=str,
        choices=[fs.value for fs in FeatureSet],
        default=FeatureSet.MLD_BFM_96.value,
        help="Conjunto de features a extrair (default: mld_bfm_96).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Diretório de saída do cache `.npz` (default automático por feature-set).",
    )
    parser.add_argument(
        "--subjects",
        nargs="+",
        default=None,
        help="Lista opcional de sujeitos (ex.: Sub001 Sub002). Se omitido, processa todos.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Reextrai sujeitos mesmo que o `.npz` já exista.",
    )
    args = parser.parse_args()

    feature_set = FeatureSet(args.feature_set)
    extractor = build_extractor(feature_set)

    default_dir = (
        root / "data" / "cache_mld_bfm"
        if feature_set == FeatureSet.MLD_BFM_96
        else root / "data" / "cache_hw_causal"
    )
    cache_dir = args.cache_dir if args.cache_dir is not None else default_dir
    subjects = args.subjects if args.subjects else discover_subjects_on_disk(args.raw_data_root)

    print(f"=== Build Feature Cache ({feature_set.value}, {feature_set.n_features} features) ===")
    print(f"Origem CSVs : {args.raw_data_root}")
    print(f"Destino .npz: {cache_dir}")
    print(f"Sujeitos ({len(subjects)}): {', '.join(subjects)}")

    t0 = time.perf_counter()
    repo = NpzSubjectCacheRepository(cache_dir=cache_dir, feature_set=feature_set)
    ensure_subjects_cached(
        raw_data_root=args.raw_data_root,
        cache_repo=repo,
        subjects=subjects,
        cfg=SignalProcessingConfig.hardware_causal(),
        overwrite=args.overwrite,
        verbose=True,
        extractor=extractor,
    )
    elapsed = time.perf_counter() - t0
    print(f"\nConcluído em {elapsed:.1f}s! Sujeitos em cache: {len(repo.list_cached_subjects())}")


if __name__ == "__main__":
    main()