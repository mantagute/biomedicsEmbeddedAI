# Camada de Hardware Vitis HLS & Vivado (`hls/`)

Módulos C++17 sintetizáveis para FPGA (**Xilinx/AMD Zynq-7000 `xc7z020clg400-1` — Digilent Zybo Z7-20 / PYNQ 3.0.1**) implementando inferência causal contínua a `100 Hz` dos 5 graus de liberdade da mão (`thumb_z` a `little_z`).

---

## 1. Arquitetura e Modularização C++

| Arquivo | Papel | Vai para o Silício? |
| :--- | :--- | :---: |
| [`hls_fixed_types.hpp`](hls_fixed_types.hpp) | Define os tipos `ap_fixed<W, I, AP_RND_INF, AP_SAT>` e provê emulador portátil bit-exact quando compilado fora do Vitis HLS (`clang++`/`g++`). | Sim (tipos) |
| [`hls_ops.hpp`](hls_ops.hpp) | Biblioteca header-only (`namespace hls_ops`, `#pragma HLS INLINE`) com as primitivas compartilhadas: Z-score + ring buffer BRAM, cálculo de lags (`t`, `t-5`, `t-10`), particionamento Dual-Stream `EDC`/`FDS`, MAC `II=1` e `OutEMA >> 2`. | Sim (inlined) |
| [`biomlp_temporal.hpp`](biomlp_temporal.hpp) / [`biomlp_temporal.cpp`](biomlp_temporal.cpp) | Top-Level **Linha A (`TD_CLASSIC_384`)**: `384` features/passo $\rightarrow$ `576` por ramo (`EDC`/`FDS`) $\rightarrow$ `24+24` $\rightarrow$ `64` $\rightarrow$ `5`. | **Sim** |
| [`ridge_temporal.hpp`](ridge_temporal.hpp) / [`ridge_temporal.cpp`](ridge_temporal.cpp) | Top-Level **Linha A (`TD_CLASSIC_384`)**: `384` features/passo $\rightarrow$ `1.152` entradas lagadas $\rightarrow$ `5`. | **Sim** |
| [`mld_biomlp_temporal.hpp`](mld_biomlp_temporal.hpp) / [`mld_biomlp_temporal.cpp`](mld_biomlp_temporal.cpp) | Top-Level **Linha B (`MLD_BFM_96`)**: `96` features/passo (`16` blocos `2×2`/músculo) $\rightarrow$ `144` por ramo $\rightarrow$ `24+24` $\rightarrow$ `64` $\rightarrow$ `5`. | **Sim** |
| [`mld_ridge_temporal.hpp`](mld_ridge_temporal.hpp) / [`mld_ridge_temporal.cpp`](mld_ridge_temporal.cpp) | Top-Level **Linha B (`MLD_BFM_96`)**: `96` features/passo $\rightarrow$ `288` entradas lagadas $\rightarrow$ `5`. | **Sim** |
| `*_weights.h` | Headers gerados por [`../scripts/export_hls_project.py`](../scripts/export_hls_project.py) contendo médias/escalas de Z-score e pesos já com *BatchNorm* fundida (ROM em BRAM). | **Sim (ROM BRAM)** |
| `*_golden.h` + `tb_*.cpp` | Vetores de teste reais (20 passos) e *testbenches* C++ para C-Simulation bit-exact antes da síntese RTL. | Não (verificação) |
| `*.cfg` | Configs do fluxo unificado **Vitis HLS 2024.2** (`vitis-run --mode hls` / `v++ -c --mode hls`) exportando IP Catalog para Vivado. | Não (build) |
| [`topographic_cnn2d.hpp`](topographic_cnn2d.hpp) / [`topographic_cnn2d.cpp`](topographic_cnn2d.cpp) | Referência arquivada da `2D-CNN (GAP)` (excluída do silício por ser estritamente Pareto-dominada no LOSO $N=21$). | Não |

---

## 2. Representação em Ponto Fixo (`AP_RND_INF`)

Configurada em [`hls_fixed_types.hpp`](hls_fixed_types.hpp):

| Typedef | Tipo `ap_fixed` | Faixa | Passo LSB | Uso no Hardware |
| :--- | :--- | :---: | :---: | :--- |
| `hls_raw_t` | `ap_fixed<24, 12, AP_RND_INF, AP_SAT>` | `[-2048, +2048)` | `2^-12` | Entrada bruta (`x_raw`) e `STD_MEAN` (cobre EMG até `~355` sem saturação) |
| `hls_bio_t` | `ap_fixed<18, 8, AP_RND_INF, AP_SAT>` | `[-128, +128)` | `2^-10` (`~0,00098`) | Pesos/ativações da `BioMLP-Temporal` (casa com multiplicadores nativos `25×18` dos `DSP48E1`) |
| `hls_ridge_t` | `ap_fixed<16, 8, AP_RND_INF, AP_SAT>` | `[-128, +128)` | `2^-8` (`0,00391`) | Pesos/saídas do `Ridge-Temporal` |
| `hls_acc_t` | `ap_fixed<32, 16, AP_RND_INF, AP_SAT>` | `[-32768, +32768)` | `2^-16` | Acumuladores MAC internos (zero overflow intermediário) |

> **Nota crítica (`AP_RND_INF`):** O modo `AP_RND` do `<ap_fixed.h>` implementa arredondamento *half-up*, enquanto `std::round` / `_q_half_away` em Python arredondam *half-away-from-zero*. Usar `AP_RND_INF` alinha o hardware bit-a-bit com a simulação Python, reduzindo o erro máximo na `BioMLP-Temporal` de `0,076°` para `0,033203°`.

---

## 3. Pipeline de Execução em Hardware (por chamada @ 100 Hz)

1. **Interface AXI-Lite (`CTRL`):** PS escreve `x_raw` + `reset_state` via MMIO vetorizado (`mmio.array`) e dispara `ap_start`.
2. **Z-score + Ring Buffer (`standardize_and_push_ring`):** Converte `x_raw` para domínio padronizado e armazena em `ring_buf[11][N_FLAT]` (BRAM), mantendo histórico causal de `0`, `50 ms` (`t-5`) e `100 ms` (`t-10`).
3. **Dual-Stream Anatômico (`partition_dual_stream` + `dual_stream_branch_relu`):** Separa os dois músculos (`EDC` e `FDS`) preservando ordem espacial de cada eletrodo (`64`/músculo na Linha A) ou bloco `2×2` (`16`/músculo na Linha B), sem `GlobalAveragePooling2D`.
4. **Fusão + Cabeça Linear (`dense_relu_layer` + `dense_linear_ema_layer`):** Calcula a camada de fusão (`48 -> 64`) e projeta nos 5 dedos com laços `#pragma HLS PIPELINE II=1`.
5. **Suavização Causal (`update_ema_shift2`):** Aplica `OutEMA` ($\alpha = 0{,}25$) como `ema + ((y_raw - ema) >> 2)` com **0 DSPs extras**.

---

## 4. Comandos de Verificação & Síntese

### A) C-Simulation Bit-Exact no Mac/Linux (`clang++`, ~1s)
```bash
# Linha A (TD_CLASSIC_384)
clang++ -std=c++17 -O2 -Wall -Wextra -Wno-unknown-pragmas -I hls hls/biomlp_temporal.cpp hls/tb_biomlp_temporal.cpp -o /tmp/tb_biomlp && /tmp/tb_biomlp
clang++ -std=c++17 -O2 -Wall -Wextra -Wno-unknown-pragmas -I hls hls/ridge_temporal.cpp hls/tb_ridge_temporal.cpp -o /tmp/tb_ridge && /tmp/tb_ridge

# Linha B (MLD_BFM_96) — após gerar pesos com `export_hls_project.py --prefix mld_`
clang++ -std=c++17 -O2 -Wall -Wextra -Wno-unknown-pragmas -I hls hls/mld_biomlp_temporal.cpp hls/tb_mld_biomlp_temporal.cpp -o /tmp/tb_mld_biomlp && /tmp/tb_mld_biomlp
clang++ -std=c++17 -O2 -Wall -Wextra -Wno-unknown-pragmas -I hls hls/mld_ridge_temporal.cpp hls/tb_mld_ridge_temporal.cpp -o /tmp/tb_mld_ridge && /tmp/tb_mld_ridge
```

### B) Síntese RTL & Exportação IP no Windows (`Vitis HLS 2024.2`)
Use o fluxo unificado `vitis-run` / `v++` a partir de `emg_loso_regression\` (substitua `biomlp_temporal` por `ridge_temporal`, `mld_biomlp_temporal` ou `mld_ridge_temporal`):
```powershell
cmd /c "C:\Xilinx\Vitis_HLS\2024.2\settings64.bat && vitis-run --mode hls --csim --config hls\mld_biomlp_temporal.cfg --work_dir hls\hls_build\mld_biomlp_temporal"
cmd /c "C:\Xilinx\Vitis_HLS\2024.2\settings64.bat && v++ -c --mode hls --config hls\mld_biomlp_temporal.cfg --work_dir hls\hls_build\mld_biomlp_temporal"
```

### C) Geração do Bitstream no Vivado 2024.2 (`subst W:` contra limite de 260 caracteres no Windows)
```powershell
subst W: $PWD
cd W:\
cmd /c "C:\Xilinx\Vivado\2024.2\settings64.bat && vivado -mode batch -source scripts\build_vivado_overlay.tcl"
```

### D) Validação Física na Zybo Z7-20 (`PYNQ 3.0.1`)
```bash
sudo -E $(which python3) run_pynq_benchmark.py \
  --model biomlp_temporal \
  --overlay-dir biomlp_temporal \
  --golden-header biomlp_temporal/biomlp_golden.h \
  --n-warmup 1 --repeat 10
```
