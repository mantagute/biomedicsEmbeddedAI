# HD-sEMG Personalized Kinematic Regression (LOSO & FPGA Pipeline)

Motor de condicionamento de sinais, extração topográfica e regressão contínua de ângulos articulares dos 5 dedos (`thumb_z`, `index_z`, `middle_z`, `ring_z`, `little_z`) a partir de gravações de **HD-sEMG (128 canais, duas matrizes 8×8 sobre os músculos EDC e FDS)** sob o protocolo **Leave-One-Subject-Out (LOSO, $N = 21$)** com **Personalização por Transfer Learning (Head Adaptation)** e exportação para **Vitis HLS / FPGA**.

> **Especificação Técnica (RFC):** Detalhes sobre o desenho do sistema, contratos de camadas, matriz de transição anti-*leakage*, fluxos de execução e *trade-offs* arquiteturais estão documentados na **[RFC-0001 (docs/ARCHITECTURE.md)](docs/ARCHITECTURE.md)**.
>
> **Fundamentação Científica & Defesa:** Comparação pedagógica e técnica de *trade-offs* entre modelos (Ridge vs. ML clássico, BioMLP Dual-Stream vs. MLP/CNN2D/RNN, UDA via PS-Norm vs. Head-TL) e co-design PS/PL em **[docs/SCIENTIFIC_RATIONALE.md](docs/SCIENTIFIC_RATIONALE.md)**.

---

## Arquitetura do Serviço (Base-Service + Pipes & Filters + Microkernel)

| Camada | Pacote / Diretório | Responsabilidade |
| :--- | :--- | :--- |
| **`domain/`** | `src/emg_loso/domain/` | Entidades imutáveis (`SignalProcessingConfig`, `RecordingInfo`, `SubjectDataset`, `FoldPartition`), enums (`FeatureSet`, `SplitRole`, `MotorTask`, `FingerDoF`), exceções, contratos (`FeatureExtractorPort`, `SubjectCacheRepositoryPort`, `AdaptableRegressorPort`) e aritmética de ponto fixo (`quantization.py`). |
| **`domain/signal/`** | `src/emg_loso/domain/signal/` | **Pipes & Filters puros (0 I/O):** `filtering.py` (Butterworth SOS 20 Hz), `windowing.py` (sincronismo $2052.52\text{ Hz} \leftrightarrow 100\text{ Hz}$ e janela causal de 150 ms), `features.py` (`TimeDomainFeatureExtractor`: `RMS`, `MAV`, `WL` normalizado), `topography.py` e `temporal.py` (lags causais + `OutEMA`). |
| **`repositories/`** | `src/emg_loso/repositories/` | `csv_repository.py` (descoberta via Regex), `cache_repository.py` (persistência atômica `.npz` parametrizada por `FeatureSet`) e `results_repository.py` (checkpoints JSON por fold + exportação CSV/JSON). |
| **`connectors/`** | `src/emg_loso/connectors/` | **Plugins do Microkernel:** `ridge_connector.py`, `mlp_connector.py`, `biomlp_connector.py` (`BioMLPRegressor` Dual-Stream EDC/FDS + `TemporalBioMlpSequence`), `cnn2d_connector.py`, `hls_export_connector.py` (BN folding & simulação) e `hls_codegen.py` (emissão de headers `.h`). |
| **`controllers/`** | `src/emg_loso/controllers/` | **Núcleo do Microkernel (sem TensorFlow/Sklearn):** `metrics.py`, `loso_controller.py`, `temporal_loso_controller.py` (LOSO temporal + estudo UDA) e `hls_export_controller.py` (geração golden bit-accurate). |
| **`hls/`** | `hls/` | Kernels C++ sintetizáveis para **Vitis HLS 2024.2** (`biomlp_temporal.{hpp,cpp,cfg}` em `ap_fixed<18, 8>`, `ridge_temporal.{hpp,cpp,cfg}` em `ap_fixed<16, 8>`, `topographic_cnn2d.{hpp,cpp}`), `hls_fixed_types.hpp` (`AP_RND_INF`), testbenches `tb_*.cpp` e headers exportados. |
| **`scripts/`** | `scripts/` | Entrypoints CLI finos e automação hardware: `run_loso_benchmark.py`, `run_temporal_loso.py`, `run_uda_and_calibration_study.py`, `export_hls_project.py`, `build_vivado_overlay.tcl`, `run_pynq_benchmark.py`, `parse_hls_reports.py`, `plot_*.py`. |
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
| `BioMLP-Temporal + UDA` | Personalizado | `18.30 ± 2.82` | `14.53 ± 1.65` | `13.81 ± 1.99` | `0.561 ± 0.100` | `0.789 ± 0.055` |
| `BioMLP-Temporal + UDA (MLD-BFM 96)` | Zero-Shot | `24.48 ± 4.10` | `20.16 ± 4.75` | `19.09 ± 3.70` | `+0.045 ± 0.648` | `0.647 ± 0.162` |
| **`Ridge-Temporal + UDA (MLD-BFM 96)`** | **Personalizado** | **`17.18 ± 2.82`** | **`13.49 ± 1.43`** | **`13.11 ± 2.05`** | **`0.623 ± 0.079`** | **`0.822 ± 0.031`** |
| `BioMLP-Temporal + UDA (MLD-BFM 96)` | Personalizado | `17.74 ± 2.57` | `14.13 ± 1.58` | `13.40 ± 1.91` | `0.585 ± 0.090` | `0.798 ± 0.039` |

### Validação Física em Silício (Zybo Z7-20, PL @ 50 MHz, PYNQ 3.0.1)

| Modelo | Linha | LUTs (`53.200`) | BRAM (`140`) | DSPs | $f_{\max}$ | PL Pura | E2E + MMIO | Max Err vs. Golden | $T_{\text{PS}}$ (ARM) + $T_{\text{PL+MMIO}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BioMLP-Temporal` (`ap_fixed<18,8>`) | A (`384`) | `1.762 (3.31%)` | `22.5 (16.1%)` | `6` | `97.7 MHz` | `628.8 µs` | `839.4 µs` | `0.0332°` | **`7.53 ms`** *(cumpre 100 Hz)* |
| `Ridge-Temporal` (`ap_fixed<16,8>`) | A (`384`) | `2.422 (4.55%)` | `7.5 (5.4%)` | `3` | `86.7 MHz` | `216.9 µs` | `432.9 µs` | `0.2695°` | **`7.13 ms`** *(cumpre 100 Hz)* |
| `mld_biomlp_temporal` (`ap_fixed<18,8>`) | B (`96`) | `1.735 (3.26%)` | `14.0 (10.0%)` | `6` | `93.3 MHz` | **`263.0 µs`** | **`405.3 µs`** | **`0.0293°`** | `17.41 ms` *(PS Python)* |
| `mld_ridge_temporal` (`ap_fixed<16,8>`) | B (`96`) | **`1.367 (2.57%)`** | **`6.5 (4.6%)`** | `4` | **`106.2 MHz`** | **`64.3 µs`** | **`199.0 µs`** | **`0.0117°`** | `17.20 ms` *(PS Python)* |
| **`mld_e2e_ridge` (`S_AXI_HP0` + Jacobi)** | **B (100% PL)** | `12.460 (23.4%)` | `28.0 (20.0%)` | `117` | `74.7 MHz` | `6.61 ms` *(E2E)* | **`7.20 ms`** | `0.0°` *(vs split)* | **`7.198 ms` (`138.9 Hz`)** |

---

## Como Executar

```bash
# 1. Testes unitários
PYTHONPATH=src python -m unittest discover -s tests -v

# 2. LOSO completo (modelos instantâneos e temporais)
PYTHONPATH=src python scripts/run_loso_benchmark.py --models ridge mlp cnn2d
PYTHONPATH=src python scripts/run_temporal_loso.py --models ridge_temporal biomlp_temporal

# 3. Gerar tabelas (CSV/MD) e figuras (PNG/PDF 300 DPI)
PYTHONPATH=src python scripts/plot_loso_results.py --models ridge mlp cnn2d ridge_temporal biomlp_temporal

# 4. Exportar pesos + sequências golden para Vitis HLS e validar C-Simulation local
PYTHONPATH=src python scripts/export_hls_project.py
clang++ -std=c++17 -O2 -Wall -Wextra -Wno-unknown-pragmas -I hls hls/biomlp_temporal.cpp hls/tb_biomlp_temporal.cpp -o /tmp/tb_biomlp && /tmp/tb_biomlp
clang++ -std=c++17 -O2 -Wall -Wextra -Wno-unknown-pragmas -I hls hls/ridge_temporal.cpp hls/tb_ridge_temporal.cpp -o /tmp/tb_ridge && /tmp/tb_ridge

# 5. Síntese HLS + Overlay Vivado 2024.2 (Zybo Z7-20) + Benchmark PYNQ 3.0.1
vitis-run --mode hls --csim --config hls/biomlp_temporal.cfg --work_dir hls/hls_build/biomlp_temporal
v++ -c --mode hls --config hls/biomlp_temporal.cfg --work_dir hls/hls_build/biomlp_temporal
vivado -mode batch -source scripts/build_vivado_overlay.tcl
sudo python3 scripts/run_pynq_benchmark.py --model biomlp_temporal --overlay-dir hls/pynq_overlays/biomlp_temporal --golden-header hls/biomlp_golden.h --n-warmup 1 --repeat 10
```
