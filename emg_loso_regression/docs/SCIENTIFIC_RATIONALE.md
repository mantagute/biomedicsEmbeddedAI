# Fundamentação Científica, Trade-offs de Modelos e Co-Design Hardware/Software

> **Propósito:** Síntese de defesa técnica e científica para apresentações em congresso, banca ou revisão por pares. Cada seção parte da **intuição física/clínica** e escala para o **formalismo matemático, métricas experimentais ($N=21$ LOSO) e impacto em silício (Zybo Z7-20)**.

---

## 1. Atribuição Científica & Desenho Experimental Fatorial ($2 \times 2$)

Este projeto estabelece uma comparação experimental controlada entre duas linhas de **representação biomédica** aplicadas ao mesmo protocolo **Leave-One-Subject-Out (LOSO, $N=21$ sujeitos, 5 DoFs contínuos da mão: `thumb_z` a `little_z`)** e implementadas fisicamente na FPGA **Digilent Zybo Z7-20 (`xc7z020clg400-1`, PYNQ 3.0.1)**:

* **Separação Lente vs. Cérebro:** O extrator de atributos (*a lente*) resume a física da janela causal de HD-sEMG (`150 ms` = `308` amostras @ `2052,52 Hz`, `128` canais divididos em duas matrizes `8×8` sobre `EDC` e `FDS`), enquanto o regressor (*o cérebro*) aprende o mapeamento contínuo para os ângulos articulares.
* **Atribuição da Linha B (`MLD-BFM`):** A Linha B é diretamente inspirada e fundamentada na abordagem de **Molinari & Elias (2026)** (*"Do Spatial Descriptors Improve Multi-DoF Finger Movement Decoding from HD sEMG?"*, arXiv:2512.13870), aplicando o *Block Field Method* (blocos espaciais `2×2` não-sobrepostos sobre cada grade `8×8`, totalizando 32 blocos) com os descritores lineares multicanal de **Wackermann (1999)** (*Int. J. Psychophysiol.*, 34(1), 65–80):
  1. **$\Sigma$ (*Effective Field Strength*):** raiz da energia espaço-temporal média no bloco `2×2` ($\sqrt{\frac{1}{K}\operatorname{tr}(\mathbf{C})}$);
  2. **$\Phi$ (*Field-Strength Variation Rate*, Hz):** taxa média de variação temporal do campo (mobilidade de Hjorth multicanal);
  3. **$\Omega$ (*Spatial Complexity* $\in [1, 4]$):** perplexidade espectral normalizada dos autovalores da covariância espacial $4\times 4$ ($\exp(-\sum \lambda'_i \ln \lambda'_i)$), invariante à escala de amplitude.

### Matriz Fatorial Controlada ($2 \times 2$)

| Dimensão | **Linha A — `TD_CLASSIC_384`** *(Baseline por Canal)* | **Linha B — `MLD_BFM_96`** *(Molinari & Elias, 2026)* |
| :--- | :--- | :--- |
| **Granularidade física** | 128 eletrodos tratados isoladamente | 32 blocos espaciais `2×2` (16 `EDC` + 16 `FDS`) |
| **Atributos / janela** | `384` (`RMS`, `MAV`, `WL` $\times$ 128) | `96` ($\Sigma$, $\Phi$, $\Omega$ $\times$ 32) — **compressão 4×** |
| **Entrada com 4 lags** | `1.536` atributos (`768` EDC + `768` FDS) | `384` atributos (`192` EDC + `192` FDS) |
| **Regressor Linear** | `Ridge-Temporal` (`TD_CLASSIC_384`) | `Ridge-Temporal` (`MLD_BFM_96`) |
| **Regressor Não-Linear** | `BioMLP-Temporal + UDA` (`TD_CLASSIC_384`) | `BioMLP-Temporal + UDA` (`MLD_BFM_96`) |

### Tese de Co-Design Hardware/Software no SoC Zynq-7020

Em um SoC heterogêneo (**PS ARM Cortex-A9 + PL FPGA**), a latência real ponta a ponta é governada por:

$$T_{\text{total}} = \underbrace{T_{\text{extração}}}_{\text{PS (ARM)}} + \underbrace{T_{\text{MMIO}}}_{\text{Barramento AXI}} + \underbrace{T_{\text{inferência}}}_{\text{PL (FPGA)}}$$

* **Linha A (`TD_CLASSIC_384`):** pré-processamento trivial no PS (`6,69 ms` no ARM Cortex-A9), com vetor de entrada 4× maior na PL (`217–629 µs`) e barramento AXI (`150 µs` de escrita) — fecha **`7,13–7,53 ms`** ponta a ponta (**cumpre `< 10 ms` @ 100 Hz**).
* **Linha B (`MLD_BFM_96` — Split PS+PL vs. E2E 100% PL):** com extração em Python/NumPy no ARM Cortex-A9, consome `17,00 ms` no PS (`98,8%` do total) e apenas `64,3–263,0 µs` na PL, somando `17,2–17,4 ms`. Ao migrar a extração MLD-BFM + Jacobi `4×4` para a própria FPGA via `S_AXI_HP0` (**`mld_e2e_ridge`**), o tempo ponta a ponta cai **2,39×** para **`7,198 ms` (`138,9 Hz`)**, cumprindo com folga a meta de `< 10 ms` com `R² = 0,623`!

### Resultados Consolidados: Linha A (`TD_384`) vs. Linha B (`MLD_BFM_96`)

| Dimensão | `Ridge-Temporal` (Linha A) | `MLD Ridge` (Linha B Split) | **`mld_e2e_ridge` (100% PL, `HP0`)** | `BioMLP + UDA` (Linha A) | **`MLD BioMLP + UDA` (Linha B)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LOSO $R^2$ / RMSE (Pers., $N=21$)** | `0,570` / `18,23°` | **`0,623` / `17,18°`** | **`0,623` / `17,18°`** | `0,561` / `18,30°` | **`0,585` / `17,74°`** ($p=0,024$) |
| **LOSO $R^2$ / $r$ (Zero-Shot)** | `-0,983` / `0,513` *(sem UDA)* | `-0,015` / `0,593` | `-0,015` / `0,593` | **`+0,052`** / `0,630` | `+0,045` / **`0,647`** |
| **LUTs / BRAM / DSPs (`xc7z020`)** | `2.422` / `7,5` / `3` | **`1.367` / `6,5` / `4`** | `12.460` / `28` / `117` | `1.762` / `22,5` / `6` | **`1.735` / `14,0` / `6`** |
| **Latência PL / E2E+MMIO (Zybo)** | `216,91` / `432,91 µs` | **`64,30` / `198,99 µs`** | `6.609` / `7.198 µs` *(inclui extração)* | `628,77` / `839,41 µs` | **`262,97` / `405,32 µs`** |
| **Potência PL / Energia por inf.** | `38 mW` / `8,24 µJ` | **`18 mW` / `1,16 µJ`** | `169 mW` / `1,12 mJ` *(E2E)* | `30 mW` / `18,86 µJ` | **`23 mW` / `6,05 µJ`** |
| **Erro Max em Silício vs. Golden** | `0,2695°` | **`0,0117°`** | **`0,0°` vs. split** | `0,0332°` | **`0,0293°`** |
| **Total PS(ARM) + MMIO + PL** | **`7,13 ms` (140 Hz)** | `17,20 ms` (`98,8%` PS) | **`7,198 ms` (138,9 Hz)** | **`7,53 ms` (133 Hz)** | `17,41 ms` (`97,7%` PS) |

---

## 2. ML Clássico — Por que `Ridge-Temporal`?

### Intuição Pedagógica
Em matrizes HD-sEMG de alta densidade, eletrodos separados por milímetros captam sinais fortemente correlacionados (**multicolinearidade**). Uma regressão linear sem regularização (OLS) atribui pesos gigantescos com sinais opostos a canais vizinhos para cancelar ruído no treino — o que explode ao trocar de sujeito. O **Ridge** aplica regularização $L_2$ ($\min_{\mathbf{W}} \|\mathbf{Y}-\mathbf{X}\mathbf{W}\|_F^2 + \alpha \|\mathbf{W}\|_F^2$), distribuindo suavemente a importância entre eletrodos vizinhos com solução analítica fechada:

$$\mathbf{W}^* = (\mathbf{X}^\top \mathbf{X} + \alpha \mathbf{I})^{-1} \mathbf{X}^\top \mathbf{Y}$$

### Comparação de Trade-offs (ML Clássico para Controle Mioelétrico em FPGA)

| Algoritmo | Estabilidade sob Multicolinearidade | Continuidade da Saída (Controle Proporcional) | Escalabilidade de Treino ($N \sim 10^5$ amostras, 21 folds) | Custo em Hardware (FPGA `xc7z020`) |
| :--- | :--- | :--- | :--- | :--- |
| **OLS (Linear sem reg.)** | Baixa ($\mathbf{X}^\top\mathbf{X}$ quase singular) | Contínua | $O(Nd^2)$ | Mínimo (MAC), mas instável em ponto fixo |
| **Lasso ($L_1$)** | Instável: zera canais vizinhos arbitrariamente (frágil a deslocamento de eletrodo) | Contínua | Iterativa | Mínimo (esparso), mas perde robustez inter-sujeito |
| **SVR (Kernel RBF)** | Boa | Contínua | Ruim: $O(N^2\text{ a }N^3)$ em memória/tempo | **Proibitivo**: armazena milhares de *support vectors* + exponenciais `exp()` |
| **Random Forest / XGBoost** | Boa | **Em degraus (descontínua)** — gera solavancos na prótese | Moderada | Alto consumo de LUTs/BRAMs para árvores profundas e comparadores irregulares |
| **`Ridge-Temporal` (Escolhido)** | **Alta** ($+\alpha\mathbf{I}$ garante inversibilidade e preservação espacial) | **Suave e contínua** (lags causais + `OutEMA`) | **Fechada e rápida** | **Mínimo**: 1 produto matriz-vetor (`MAC`) |

### Evidência Experimental (Linha A — $N=21$ LOSO & Zybo Z7-20)
* **Desempenho LOSO:** `R² = 0,570 ± 0,187`, `RMSE = 18,23 ± 4,93°`, `r = 0,810 ± 0,054` (Personalizado) vs. `R² = -0,983 ± 1,874` (Zero-Shot sem adaptação).
* **Silício Zybo Z7-20 (`ap_fixed<16, 8>`, PL @ 50 MHz):** `2.422 LUTs` (`4,55%`), `1.025 FFs` (`0,96%`), `3 DSP48E1` (`1,36%`), `7,5 BRAM` (`5,36%`), `WNS = +8,464 ns` ($f_{\max} = 86,69\text{ MHz}$), `PL = 216,91 µs`, `E2E = 432,91 µs` (`2.310 inf/s` E2E / `4.610 inf/s` PL), `38 mW` dinâmicos na PL (`8,2 µJ/inf`), erro máximo vs. Golden = `0,269531°`.
* **Limitação:** Por ser estritamente linear, não modela saturações musculares nem sinergias não-lineares entre dedos e falha mais severamente em Zero-Shot inter-sujeito.

---

## 3. Deep Learning Embarcado — Por que `BioMLP-Temporal`?

### Intuição Pedagógica
Existem duas formas comuns — e problemáticas — de aplicar redes neurais em HD-sEMG:
1. **`DeepMLP` monolítica:** mistura todos os 128 canais na primeira camada, criando conexões espúrias entre músculos antagonistas e inflando parâmetros.
2. **`TopographicCNN2D` com `GlobalAveragePooling2D (GAP)`:** reduz cada mapa espacial de características à sua média global antes da cabeça densa. Em visão computacional isso confere invariância à translação; porém, **na biomecânica do antebraço, *onde* a contração ocorre define *qual* dedo está se movendo**. O `GAP` destrói a coordenada somatotópica!

A **`BioMLP-Temporal`** injeta **viés indutivo anatômico (Dual-Stream Agonista/Antagonista)**:
* **Ramo Extensor (`EDC`):** processa exclusivamente as features do dorso do antebraço (`Dense(64) -> BN -> ReLU`).
* **Ramo Flexor (`FDS`):** processa exclusivamente as features da face palmar (`Dense(64) -> BN -> ReLU`).
* **Fusão Sinérgica (`Concat(128) -> Dense(64) -> BN -> ReLU -> Dense(5)`):** aprende o balanço de co-contração extensor/flexor mantendo 100% da identidade espacial de cada eletrodo/bloco e usando **exclusivamente camadas lineares + `ReLU`** (*BatchNorm* fundida nos pesos durante a exportação HLS).

### Comparação de Trade-offs (Redes Neurais para FPGA)

| Arquitetura | Preservação Espacial (`EDC`/`FDS`) | Parâmetros / Overfitting LOSO | Acurácia LOSO ($N=21$ Personalizado) | Viabilidade em FPGA (`xc7z020`) |
| :--- | :--- | :--- | :--- | :--- |
| **`DeepMLP (128-64)`** | Mistura antagonistas na entrada | ~43% mais parâmetros na 1ª camada vs. Dual-Stream | `R² = 0,552 ± 0,113`, `RMSE = 18,57 ± 3,40°` | Boa, mas pior regularização anatômica |
| **`TopographicCNN2D (GAP)`** | **Quebrada pelo `GAP`** (perde posição espacial) | Baixo nº de pesos, mas alto erro estrutural | **`R² = 0,480 ± 0,088`, `RMSE = 20,09 ± 3,02°` (Pior)** | Descartada: estritamente Pareto-dominada + buffers 2D (`LineBuffer`) sem retorno em acurácia |
| **`LSTM / GRU / TCN` profunda** | Depende do encoder | Alto risco de *overfit* temporal inter-sujeito | Estado recorrente contínuo | Alto custo de hardware: funções transcendentais (`sigmoid`, `tanh`), dependências recorrentes sequenciais e maior latência/BRAM |
| **`BioMLP-Temporal` (Escolhida)** | **Preservada integralmente (Dual-Stream sem `GAP`)** | Enxuta (~43% menos na 1ª camada) | **`R² = 0,564 ± 0,103`, `RMSE = 18,36 ± 3,40°`** *(Zero-Shot `+UDA`: `R² = +0,052`)* | **Excelente**: 100% `Dense + ReLU` com *ring buffer* em BRAM; sem ativação transcendental |

### Evidência Experimental (Linha A — Zybo Z7-20, `ap_fixed<18, 8>`, PL @ 50 MHz)
* **Recursos:** `1.762 LUTs` (`3,31%`), `1.495 FFs` (`1,41%`), `6 DSP48E1` (`2,73%`), `22,5 BRAM` (`16,07%`).
* **Temporização & Potência:** `WNS = +9,762 ns` ($f_{\max} = 97,68\text{ MHz}$), `PL = 628,77 µs`, `MMIO Write = 150,30 µs`, `MMIO Read = 60,34 µs`, `E2E = 839,41 µs` (`1.191 inf/s` E2E / `1.590 inf/s` PL), `30 mW` dinâmicos na PL (`18,9 µJ/inf`).
* **Fidelidade Numérica:** `Max Abs Error = 0,033203°`, `RMSE = 0,014872°` (bit-exact com C-Simulação usando `AP_RND_INF`). Note que o `Ridge` é **2,9× mais rápido na PL**, mas a `BioMLP` entrega estabilidade muito superior em Zero-Shot (+UDA) e menor variância inter-sujeito (`DP RMSE = 2,82°` vs. `4,93°` no `Ridge-Temporal`).

---

## 4. Generalização Inter-Sujeito (LOSO): `GlobalScaler` vs. `UDA (PS-Norm)` vs. `Head-TL`

No cenário clínico real, o usuário novo nunca viu o modelo. Diferenças de espessura adiposa, impedância da pele e pequeno deslocamento de eletrodos geram ***covariate shift*** severo: o mesmo ângulo de dedo produz amplitudes de EMG muito diferentes entre sujeitos.

| Regime | Precisa de Rótulos Cinemáticos (Vicon/Luva)? | O que faz matematicamente | Resultado Medido (Linha A) | Custo na FPGA (PL) |
| :--- | :--- | :--- | :--- | :--- |
| **`GlobalScaler` (Baseline)** | Não no teste | Normaliza todos com média/desvio fixos do treino | `BioMLP-Temporal` Zero-Shot ($N=21$): `R² = -0,244`, `RMSE = 26,60°` | Zero |
| **`UDA via PS-Norm`** | **Não (0 rótulos!)** | Z-score por sujeito ($\tilde{\mathbf{x}}_s = \frac{\mathbf{x}_s - \mu_s}{\sigma_s}$) usando apenas EMG não-rotulado do alvo | $N=21$ (`BioMLP-Temporal + UDA`): `R² = +0,052`, `RMSE = 24,54°`. Estudo 5 sujeitos: salta para **`R² = +0,205` (`RMSE = 23,98°`)** vs. `-0,303` no `Ridge` | **Zero na PL** (apenas escala/offset pré-MMIO no PS ARM) |
| **`Head-TL` (`adapt_head`)** | Sim (poucos segundos de calibração guiada) | Congela backbone $f_\theta$ e recalibra só `Dense(5)` via Ridge (`325` parâmetros) | Com apenas **25% de calibração (~8,7 s/tarefa)**: **`R² = 0,556`, `RMSE = 18,45°`** vs. `R² = 0,567`, `RMSE = 18,21°` com 100% | **Zero ressíntese** se pesos atualizáveis via AXI ou recalibração no ARM |

---

## 5. Protocolo de Treinamento e Adaptação (*Cross-Subject LOSO + PS-Norm UDA + Frozen-Backbone Head-TL*)

A abordagem formal de treinamento do projeto combina **três mecanismos complementares**, desenhados para evitar vazamento de dados (*data leakage*) e tornar o modelo prático em clínica e embarcado em FPGA:

> **Nome formal:** *Cross-Subject Multi-Source Pre-Training* sob validação **LOSO ($N=21$)** + **UDA não-supervisionada (`PS-Norm`)** + **Transfer Learning por Adaptação de Cabeça Linear (`Frozen-Backbone Head-TL`)**.

### Fluxo em 4 Estágios (do Pedagógico ao Técnico)

1. **A Regra de Validação — LOSO ($N=21$ folds):**
   * *Intuição:* Funciona como uma **"prova surpresa em um paciente inédito"**. Em cada fold, `20` sujeitos formam o conjunto de treino (*source*) e o `21º` sujeito fica estritamente isolado (*target*).
   * *Barreira anti-leakage:* `FoldPartition` bloqueia a presença do sujeito alvo no treino, e dentro do sujeito alvo a repetição `rep2` fica trancada exclusivamente para avaliação final (nunca usada em normalização nem calibração).

2. **Estágio 1 — Pré-Treino Multi-Sujeito (*Multi-Subject Supervised Pre-Training*):**
   * *Intuição:* Ensinar ao modelo a "gramática universal" da ativação muscular `EDC`/`FDS` cruzando `20` anatomias diferentes. Antes de concatenar os dados, aplicamos **`PS-Norm`** individual (Z-score por sujeito de origem) para remover diferenças de espessura de pele e impedância.
   * **Na `BioMLP-Temporal`:** Aprendizado supervisionado via ***Backpropagation*** com otimizador **`Adam`**, função de perda **`MSE`**, *mini-batches* de `1.024` janelas montadas sob demanda (`TemporalBioMlpSequence`), **Dropout (`0,2`)**, **Batch Normalization** e **Early Stopping** (10% de validação interna).
   * **No `Ridge-Temporal`:** Solução **analítica fechada** por blocos (`fit_ridge_temporal_chunked`) das Equações Normais Regularizadas $L_2$: $\mathbf{W}^* = (\mathbf{X}^\top\mathbf{X} + \alpha\mathbf{I})^{-1}\mathbf{X}^\top\mathbf{Y}$.

3. **Estágio 2 — Avaliação Zero-Shot com UDA (`PS-Norm`, 0 rótulos):**
   * *Intuição:* Testar o paciente novo **sem nenhuma câmera Vicon/luva de calibração**.
   * *Mecanismo:* Estimamos $(\mu_{\text{alvo}}, \sigma_{\text{alvo}})$ usando **apenas o sinal de EMG não-rotulado** de `rep0 + rep1` do sujeito alvo, alinhamos sua amplitude ao espaço canônico do modelo e avaliamos diretamente em `rep2` com filtro causal **`OutEMA`** ($\alpha = 0{,}25$).

4. **Estágio 3 — Personalização Supervisionada (*Transfer Learning — Frozen-Backbone Head-TL*):**
   * *Intuição:* Afinar apenas o "tradutor final" para a mão daquele paciente, preservando integralmente o conhecimento anatômico aprendido nos `20` sujeitos.
   * *Mecanismo na `BioMLP-Temporal`:*
     1. Congela 100% do *backbone* $f_\theta$ (`EDC`, `FDS` e camada de fusão — `backbone.trainable = False`);
     2. Extrai o espaço latente de `64` dimensões sobre os dados rotulados de calibração (`rep0 + rep1`);
     3. Recalibra **apenas a cabeça linear `Dense(5)`** (`64 × 5 + 5 = 325` pesos) via **Ridge em forma fechada** (`adapt_head`, em milissegundos, sem *backpropagation* e sem *catastrophic forgetting*);
     4. Avalia no mesmo teste intocado (`rep2`) com `OutEMA`. *(No `Ridge-Temporal`, ajusta-se a regressão Ridge linear diretamente em `rep0 + rep1`.)*

| Estágio | Objetivo | Dados do Sujeito Alvo Usados | Otimização / Solver | Onde Roda no Sistema |
| :--- | :--- | :--- | :--- | :--- |
| **Pré-Treino Multi-Sujeito** | Aprender representação universal | **Nenhum** (`0` amostras do alvo) | `Adam + MSE` (`BioMLP`) / `L2` fechado (`Ridge`) | Offline (Workstation/Servidor) |
| **Zero-Shot + UDA (`PS-Norm`)** | Alinhar amplitude sem rótulos | Apenas EMG de `rep0+rep1` (`0` ângulos) | Z-score $(\mu_{\text{alvo}}, \sigma_{\text{alvo}})$ | PS (ARM) pré-MMIO + Inferência PL |
| **Personalização (`Head-TL`)** | Ajuste fino específico do paciente | EMG + Ângulos de `rep0+rep1` | **Ridge fechado** só nos `325` pesos finais | PS (ARM) em ms (backbone congelado) |

> **Resumo de defesa (15 segundos):** *"Treinamos sob **LOSO ($N=21$)** em três estágios: **pré-treino supervisionado multi-sujeito** com **UDA não-supervisionada (`PS-Norm`)** para alinhar impedância/pele; avaliação **Zero-Shot** sem rótulos cinemáticos; e **Transfer Learning com backbone congelado (`Head-TL`)**, recalibrando só a camada linear final via Ridge em forma fechada com poucos segundos de calibração."*

---

## 6. Narrativa de Co-Design (3 Atos), Fronteira de Pareto e ML Clássico vs. Deep Learning

### 6.1 A Narrativa Completa em 3 Atos

1. **Ato 1 — O Salto no Software (LOSO $N=21$):** Sair de `TD_CLASSIC_384` (eletrodos isolados) para `MLD_BFM_96` (blocos espaciais `2×2` de Molinari & Elias, 2026) reduziu o vetor de entrada em **4×** e elevou ambos os modelos no regime personalizado: **`Ridge-Temporal` saltou de `R² = 0,570` para `0,623 ± 0,079`** (`RMSE = 17,18°`, desvio-padrão `2,3×` menor), e **`BioMLP-Temporal + UDA` venceu em `16/21` sujeitos** (`R² = 0,561 → 0,585`, Wilcoxon $p = 0,024$ em RMSE), melhorando `4` de `5` dedos (com `+0,088` no polegar e `+0,087` no mínimo).
2. **Ato 2 — O Gargalo no ARM (Lei de Amdahl):** Ao embarcar apenas o regressor na Zybo Z7-20, `mld_ridge_temporal` executou em apenas **`64,3 µs`** na PL (`2,57%` LUTs, `18 mW`). Porém, medir o sistema completo (`PS + MMIO + PL`) revelou que calcular `32` covariâncias `4×4` e autovalores em Python/NumPy no ARM Cortex-A9 custava **`17,00 ms`** (`98,8%` do total `17,20 ms`), estourando a janela *hard real-time* de `10 ms` (`100 Hz`), enquanto a Linha A já fechava em **`7,13–7,53 ms`**.
3. **Ato 3 — A Virada Full-PL (`mld_e2e_ridge` via `S_AXI_HP0` + Jacobi `4×4`):** Ao mover a própria extração `MLD-BFM` para dentro da FPGA via porta DMA `S_AXI_HP0` + leitura em passe único (`~2,4 KB`) + rotações determinísticas de **Jacobi Cíclico `4×4`**, o tempo ponta a ponta caiu **`2,39×`** — de `17,20 ms` (`58 Hz`) para **`7,198 ms` (`138,9 Hz`)**, cumprindo `< 10 ms` com `2,80 ms` de folga e mantendo **`R² = 0,623`**.

---

### 6.2 Mapa de Decisão (Por que a Linha B não é "sempre" superior?)

Nenhum modelo domina todos os eixos simultaneamente — o projeto entrega uma **Fronteira de Pareto clara** conforme a restrição do dispositivo alvo:

| Cenário / Restrição de Produto | Solução Ótima no Projeto | Métrica Chave |
| :--- | :--- | :--- |
| **Máxima acurácia (`R² = 0,623`) + `< 10 ms` na Zybo Z7-20 (`xc7z020`)** | **`mld_e2e_ridge`** (Linha B 100% PL via `S_AXI_HP0`) | `7,198 ms` (`138,9 Hz`), `117 DSPs`, `23,4%` LUTs, `169 mW` PL |
| **FPGA menor (`xc7z010`, teto `80 DSPs`) ou potência PL mínima (`< 40 mW`) em `100 Hz`** | **Linha A (`TD_CLASSIC_384` + `Ridge`/`BioMLP`)** | `7,13–7,53 ms` (`133–140 Hz`), `3–6 DSPs`, `< 4,6%` LUTs, `30–38 mW` PL |
| **Zero calibração supervisionada no paciente (`0` rótulos Vicon)** | **`BioMLP-Temporal + UDA` (Linha A ou B)** | `RMSE = 24,5°`, Pearson `r = 0,630–0,647` *(empate técnico em $R^2$)* |
| **Apenas aceleração da inferência com extração já pronta no PS (em C/NEON)** | **`mld_ridge_temporal`** (Linha B Split) | `64,3 µs` PL (`15.552 inf/s`), `2,57%` LUTs, `1,16 µJ/inf`, `0,0117°` erro |

---

### 6.3 Análise Crítica: Por que `Ridge-Temporal` (`0,623`) superou `BioMLP-Temporal` (`0,585`) no Personalizado?

À primeira vista parece contraintuitivo um modelo linear clássico superar uma rede neural profunda — mas há **três causas mecânicas precisas** que explicam esse resultado e apontam onde aprofundar o estudo de Deep Learning:

1. **Linearização Física Prévia (*Domain Kernel*):** Na Linha A, a `BioMLP` compensava a falta de descritores acoplados aprendendo relações não-lineares entre canais vizinhos (`R²` similar com metade do desvio-padrão do `Ridge`). Na Linha B, $\Sigma$, $\Phi$ e $\Omega$ já embutem transformações não-lineares fortes (norma de Frobenius, derivada temporal e entropia espectral da covariância `4×4`), tornando o mapeamento `MLD-BFM -> ângulos` quase linear dentro de um mesmo sujeito.
2. **Assimetria de Graus de Liberdade na Personalização:** Com `100%` dos dados de calibração (`rep0 + rep1`, ~112 mil janelas), o `Ridge-Temporal (MLD-BFM)` ajusta **todos os `288 × 5 = 1.440` pesos** diretamente na anatomia do usuário alvo. Já a `BioMLP-Temporal` usa *Frozen-Backbone Head-TL*: ela congela o extrator compacto (`24` neurônios por ramo, treinado nos outros `20` sujeitos) e recalibra apenas **`64 × 5 = 325` pesos finais** — um subespaço 4,4× menor.
3. **Por que a `BioMLP` ainda é indispensável (e onde aprofundar DL):**
   * No **Zero-Shot (`0` rótulos)** e com **calibração mínima (*Few-Shot* `10%–25%`)**, a projeção não-linear multi-sujeito da `BioMLP` generaliza melhor que uma matriz linear global;
   * Além disso, a `BioMLP` testada aqui tinha gargalo propositalmente estreito (`branch_units=24`, sem atalho linear *skip-connection* nem `fine-tuning` leve de `2–3` épocas na calibração).
   * **Próximas frentes de DL frutíferas sobre Linha A e B:**
     1. **`ResBioMLP` (Dual-Stream + *Skip-Connection* Linear):** somar um atalho linear direto `x -> y` ao ramo não-linear `BioMLP` garante piso igual ao `Ridge` no personalizado mantendo a vantagem no Zero-Shot/`Few-Shot`;
     2. **Curva *Few-Shot* (`10%`, `25%`, `50%`, `100%`) na Linha B:** testar se `BioMLP (MLD-BFM 96)` continua batendo o `Ridge (MLD-BFM 96)` com poucos segundos de calibração (~`3,5–8,7 s/tarefa`), como ocorreu na Linha A;
     3. **TCN Causal 1D leve (`Conv1D` dilatada sobre 10–15 frames de `96` features):** como a Linha B reduziu a entrada em `4×`, agora cabe uma TCN temporal rasa na FPGA sem estourar BRAM.

---

## 7. Perguntas Difíceis de Banca & Respostas ("Na Ponta da Língua")

1. **"O MLD-BFM é um novo modelo neural concorrente da BioMLP?"**
   > **Não.** O MLD-BFM é uma **camada de representação biomédica (extração de atributos)** baseada em campos locais `2×2` ($\Sigma, \Phi, \Omega$). Por ser agnóstico ao regressor, aplicamos exatamente o mesmo MLD-BFM tanto no `Ridge-Temporal` quanto na `BioMLP-Temporal` para isolar o efeito das features vs. o efeito da arquitetura de inferência.

2. **"Por que vocês não embarcaram a `TopographicCNN2D` na FPGA?"**
   > Porque ela foi **estritamente Pareto-dominada** no benchmark LOSO ($N=21$): teve o pior desempenho preditivo personalizado (`R² = 0,480`, `RMSE = 20,09°` contra `0,564` da `BioMLP-Temporal` e `0,570` do `Ridge-Temporal`), pois o `GlobalAveragePooling2D` apaga a localização somatotópica dos eletrodos. Embarcá-la gastaria mais BRAM/LUTs com *line buffers* 2D para entregar pior acurácia.

3. **"Por que não usar LSTM, GRU ou Transformer para modelar o tempo?"**
   > Para controle mioelétrico de baixa latência em uma Zynq-7020 de baixo custo, **lags causais empilhados em *ring buffer* + `OutEMA`** já capturam o atraso eletromecânico (~50–150 ms) sem dependências recorrentes sequenciais e sem funções transcendentais (`tanh`/`sigmoid`/`softmax`) no hardware. Isso permitiu atingir `629 µs` na PL com apenas `3,31%` das LUTs e erro `0,033°`.

4. **"Qual a vantagem prática da FPGA sobre rodar tudo no ARM Cortex-A9 (ou em GPU)?"**
   > Duas vantagens determinísticas: (1) **latência sub-milissegundo previsível (hard real-time)** — `217 µs` a `629 µs` na PL contra escalonamento não-determinístico de SO em CPU, sobrando margem folgada dentro do ciclo de `10 ms` (`100 Hz`) do controle protético; e (2) **eficiência energética extrema** — apenas `30–38 mW` dinâmicos na PL (`8–19 µJ` por inferência) ocupando `< 5%` das LUTs, permitindo coexistência com DSP/controle de motores no mesmo silício.

5. **"Como o UDA via PS-Norm ajuda um paciente na prática se ele não tiver um sistema Vicon?"**
   > O *covariate shift* inter-sujeito vem principalmente de amplitude/impedância cutânea. Como o `PS-Norm` exige apenas a média e o desvio-padrão do próprio sinal de EMG sem nenhum ângulo de referência (*0 rótulos*), basta o paciente movimentar a mão livremente por alguns segundos para alinhar seu domínio estatístico ao modelo — e quando há calibração supervisionada mínima (~8,7 s/tarefa = 25%), o `Head-TL` já recupera 98% do desempenho máximo (`R² = 0,556` vs. `0,567`).

6. **"O que se ganha ao comparar a Linha A (`TD_384`) contra a Linha B (`MLD_BFM_96`) no hardware?"**
   > Provamos **e resolvemos** a **Lei de Amdahl aplicada a SoCs biomédicos**: no modelo separado PS+PL, o `MLD_BFM_96` eleva o `Ridge-Temporal` ao recorde **`R² = 0,623`** (e vitória $p=0,024$ na `BioMLP`) e acelera a inferência na PL para `64,3 µs`, mas a extração em Python no ARM custa `17,0 ms` (`98,8%` do tempo), estourando os `10 ms` (`17,20 ms` totais). Ao mover também a extração MLD-BFM + Jacobi `4×4` para dentro da PL via `S_AXI_HP0` (**`mld_e2e_ridge`**, `117 DSPs`, `23,4%` LUTs), derrubamos a latência ponta a ponta para **`7,198 ms` (`138,9 Hz`)** — entregando simultaneamente **tempo real `< 10 ms`** e a **melhor acurácia LOSO**.
