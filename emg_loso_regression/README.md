# HD-sEMG Personalized Kinematic Regression (LOSO & FPGA Pipeline)

Motor de condicionamento de sinais, extração topográfica e regressão contínua de ângulos articulares dos 5 dedos (`thumb_z`, `index_z`, `middle_z`, `ring_z`, `little_z`) a partir de gravações de **HD-sEMG (128 canais, duas matrizes 8×8 sobre os músculos EDC e FDS)** sob o protocolo **Leave-One-Subject-Out (LOSO, $N = 21$)** com **Personalização por Transfer Learning (Head Adaptation)** e exportação para **Vitis HLS / FPGA**.

> **Especificação Técnica (RFC):** Detalhes sobre o desenho do sistema, contratos de camadas, matriz de transição anti-*leakage*, fluxos de execução e *trade-offs* arquiteturais estão documentados na **[RFC-0001 (docs/ARCHITECTURE.md)](docs/ARCHITECTURE.md)**.

---

## Arquitetura do Serviço (Base-Service + Pipes & Filters + Microkernel)

| Camada | Pacote / Diretório | Responsabilidade |
| :--- | :--- | :--- |
| **`domain/`** | `src/emg_loso/domain/` | Entidades imutáveis (`SignalProcessingConfig`, `RecordingInfo`, `SubjectDataset`, `FoldPartition`), enums (`SplitRole`, `MotorTask`, `FingerDoF`), exceções e contratos (`SubjectCacheRepositoryPort`, `AdaptableRegressorPort`). |
| **`domain/signal/`** | `src/emg_loso/domain/signal/` | **Pipes & Filters puros (0 I/O):** `filtering.py` (Butterworth SOS 20 Hz), `windowing.py` (sincronismo $2052.52\text{ Hz} \leftrightarrow 100\text{ Hz}$ e janela causal de 150 ms), `features.py` (`RMS`, `MAV`, `WL` normalizado) e `topography.py` (`(N, 384) <-> (N, 8, 8, 6)`). |
| **`repositories/`** | `src/emg_loso/repositories/` | `csv_repository.py` (descoberta via Regex das gravações dinâmicas) e `cache_repository.py` (persistência atômica e idempotente em `.npz` por sujeito). |
| **`connectors/`** | `src/emg_loso/connectors/` | **Plugins do Microkernel:** `ridge_connector.py` (`RidgeRegressor` em blocos), `mlp_connector.py` (`DeepMLPRegressor`), `biomlp_connector.py` (`BioMLPRegressor` Dual-Stream EDC/FDS), `cnn2d_connector.py` (`TopographicCNN2D`) e `hls_export_connector.py` (BN folding, simulação `ap_fixed<W, I>` e gerador de headers `.h`). |
| **`controllers/`** | `src/emg_loso/controllers/` | **Núcleo do Microkernel:** `metrics.py` (RMSE, MAE, NRMSE, $R^2$, Pearson $r$ vetorizados Multi-DoF) e `loso_controller.py` (orquestração LOSO anti-*leakage* com `FeatureStandardizer` e `OutEMA` causal). |
| **`hls/`** | `hls/` | Kernels C++ sintetizáveis para **Vitis HLS manual** (`biomlp_temporal.{hpp,cpp}` em `ap_fixed<18, 8>`, `ridge_temporal.{hpp,cpp}` em `ap_fixed<16, 8>`, `topographic_cnn2d.{hpp,cpp}`), `hls_fixed_types.hpp`, testbenches `tb_*.cpp` e headers exportados. |
| **`scripts/`** | `scripts/` | Entrypoints CLI: `run_loso_benchmark.py`, `run_temporal_loso.py`, `run_uda_and_calibration_study.py`, `plot_loso_results.py`, `plot_clinical_analysis.py` e `export_hls_project.py`. |
| **`tests/`** | `tests/` | Suíte unitária (`unittest` / `pytest`) validando contratos anti-*leakage*, pipeline DSP, filtros temporais sem vazamento, quantização `ap_fixed` e parser de relatórios HLS. |

---

## Resultados Oficiais LOSO ($N = 21$ Sujeitos, 5 Dedos, Pipeline Causal)

Resultados completos e figuras em [`results/figures/`](results/figures/):

| Modelo | Regime | RMSE (°) | NRMSE (%) | MAE (°) | $R^2$ | Pearson $r$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Ridge (Linear)` | Zero-Shot | `32.60 ± 11.24` | `26.88 ± 9.05` | `25.47 ± 7.55` | `-0.889 ± 1.705` | `0.499 ± 0.186` |
| `DeepMLP (128-64)` | Zero-Shot | `26.44 ± 5.44` | `21.70 ± 5.13` | `20.65 ± 4.03` | `-0.138 ± 0.791` | `0.603 ± 0.187` |
| `TopographicCNN2D (GAP)` | Zero-Shot | `26.44 ± 3.93` | `21.66 ± 5.15` | `20.99 ± 3.83` | `-0.121 ± 0.848` | `0.599 ± 0.127` |
| `Ridge-Temporal` | Zero-Shot | `33.07 ± 12.13` | `27.25 ± 9.79` | `25.88 ± 8.43` | `-0.983 ± 1.874` | `0.513 ± 0.185` |
| `BioMLP-Temporal` | Zero-Shot | `26.60 ± 6.01` | `21.99 ± 6.20` | `21.22 ± 4.98` | `-0.244 ± 1.191` | `0.604 ± 0.193` |
| **`BioMLP-Temporal + UDA`** | **Zero-Shot** | **`24.54 ± 4.38`** | **`20.08 ± 5.24`** | **`19.09 ± 3.94`** | **`+0.052 ± 0.765`** | **`0.630 ± 0.200`** |
| `Ridge (Linear)` | Personalizado | `18.44 ± 4.81` | `14.44 ± 2.78` | `13.98 ± 2.52` | `0.560 ± 0.175` | `0.801 ± 0.055` |
| `DeepMLP (128-64)` | Personalizado | `18.57 ± 3.40` | `14.66 ± 1.83` | `13.95 ± 2.02` | `0.552 ± 0.113` | `0.788 ± 0.041` |
| `TopographicCNN2D (GAP)` | Personalizado | `20.09 ± 3.02` | `15.90 ± 1.63` | `15.23 ± 2.02` | `0.480 ± 0.088` | `0.738 ± 0.044` |
| **`Ridge-Temporal`** | **Personalizado** | **`18.23 ± 4.93`** | **`14.26 ± 2.91`** | `13.72 ± 2.57` | **`0.570 ± 0.187`** | **`0.810 ± 0.054`** |
| `BioMLP-Temporal` | Personalizado | `18.36 ± 3.40` | `14.51 ± 2.02` | **`13.71 ± 2.08`** | `0.564 ± 0.103` | `0.791 ± 0.044` |
| **`BioMLP-Temporal + UDA`** | **Personalizado** | `18.30 ± 2.82` | `14.53 ± 1.65` | `13.81 ± 1.99` | `0.561 ± 0.100` | `0.789 ± 0.055` |

---

## Como Executar

```bash
# 1. Testes unitários
PYTHONPATH=src python -m unittest discover -s tests -v

# 2. LOSO completo (modelos instantâneos e temporais)
PYTHONPATH=src python scripts/run_loso_benchmark.py --models ridge mlp cnn2d
PYTHONPATH=src:scripts python scripts/run_temporal_loso.py --models ridge_temporal biomlp_temporal

# 3. Gerar tabelas (CSV/MD) e figuras (PNG/PDF 300 DPI)
PYTHONPATH=src python scripts/plot_loso_results.py --models ridge mlp cnn2d ridge_temporal biomlp_temporal

# 4. Exportar pesos + sequências golden para Vitis HLS e validar C-Simulation local
PYTHONPATH=src python scripts/export_hls_project.py
clang++ -std=c++17 -O2 -Wall -Wextra -Wno-unknown-pragmas -I hls hls/biomlp_temporal.cpp hls/tb_biomlp_temporal.cpp -o /tmp/tb_biomlp && /tmp/tb_biomlp
clang++ -std=c++17 -O2 -Wall -Wextra -Wno-unknown-pragmas -I hls hls/ridge_temporal.cpp hls/tb_ridge_temporal.cpp -o /tmp/tb_ridge && /tmp/tb_ridge

# 5. Síntese multi-plataforma no servidor Linux (Zynq-7010, Zynq-7020, ZCU104) e extração de métricas
vitis_hls -f hls/run_synth_matrix.tcl
python scripts/parse_hls_reports.py --build-dir hls/hls_build --out-dir results/hls
```
