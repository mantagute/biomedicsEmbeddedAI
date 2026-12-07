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
| **`connectors/`** | `src/emg_loso/connectors/` | **Plugins do Microkernel:** `ridge_connector.py` (`RidgeRegressor` em blocos), `mlp_connector.py` (`DeepMLPRegressor`), `cnn2d_connector.py` (`TopographicCNN2D`) e `hls_export_connector.py` (BN folding, simulação `ap_fixed<W, I>` e gerador de headers `.h`). |
| **`controllers/`** | `src/emg_loso/controllers/` | **Núcleo do Microkernel:** `metrics.py` (RMSE, MAE, NRMSE, $R^2$, Pearson $r$ vetorizados Multi-DoF) e `loso_controller.py` (orquestração LOSO anti-*leakage* com `FeatureStandardizer`). |
| **`hls/`** | `hls/` | Kernel C++ sintetizável para **Vitis HLS manual** (`topographic_cnn2d.hpp`, `topographic_cnn2d.cpp`, `tb_topographic_cnn2d.cpp`) em `ap_fixed<16, 8>`. |
| **`scripts/`** | `scripts/` | Entrypoints CLI: `run_loso_benchmark.py` (execução LOSO isolada por fold com checkpoint JSON) e `plot_loso_results.py` (tabelas e figuras 300 DPI). |

---

## Resultados Oficiais LOSO ($N = 21$ Sujeitos, 5 Dedos, Pipeline Causal)

Resultados completos e figuras em [`results/figures/`](results/figures/):

| Modelo | Regime | RMSE (°) | NRMSE (%) | MAE (°) | $R^2$ | Pearson $r$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Ridge (Linear)` | Zero-Shot | `32.60 ± 11.24` | `26.88 ± 9.05` | `25.47 ± 7.55` | `-0.889 ± 1.705` | `0.499 ± 0.186` |
| `DeepMLP (128-64)` | Zero-Shot | `26.44 ± 5.44` | `21.70 ± 5.13` | `20.65 ± 4.03` | `-0.138 ± 0.791` | `0.603 ± 0.187` |
| `TopographicCNN2D (GAP)` | Zero-Shot | `26.44 ± 3.93` | `21.66 ± 5.15` | `20.99 ± 3.83` | `-0.121 ± 0.848` | `0.599 ± 0.127` |
| `Ridge (Linear)` | Personalizado | `18.44 ± 4.81` | `14.44 ± 2.78` | `13.98 ± 2.52` | `0.560 ± 0.175` | `0.801 ± 0.055` |
| `DeepMLP (128-64)` | Personalizado | `18.57 ± 3.40` | `14.66 ± 1.83` | `13.95 ± 2.02` | `0.552 ± 0.113` | `0.788 ± 0.041` |
| `TopographicCNN2D (GAP)` | Personalizado | `20.09 ± 3.02` | `15.90 ± 1.63` | `15.23 ± 2.02` | `0.480 ± 0.088` | `0.738 ± 0.044` |

---

## Como Executar

```bash
# Rodar LOSO completo (com checkpoint por fold e isolamento de memória)
PYTHONPATH=src python scripts/run_loso_benchmark.py --models ridge mlp cnn2d

# Gerar tabelas (CSV/MD) e figuras (PNG/PDF 300 DPI)
PYTHONPATH=src python scripts/plot_loso_results.py --models ridge mlp cnn2d
```
