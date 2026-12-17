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
* **Linha B (`MLD_BFM_96`):** desloca inteligência fisiológica para a extração (`17,00 ms` em Python/NumPy no ARM Cortex-A9, `98%` do tempo total), entregando à FPGA uma entrada **4× mais enxuta** que reduz a PL para **`64,3–263,0 µs`** (`2,4×–3,4×` mais rápida) e economiza até `43,6%` de LUTs e `37,8%` de BRAM. O experimento no silício prova que, com a extração no PS em Python, o total fica em `17,2–17,4 ms`, indicando o co-design de mover a extração MLD-BFM para C/NEON ou para a própria PL (>96% da FPGA livre).

### Resultados Consolidados: Linha A (`TD_384`) vs. Linha B (`MLD_BFM_96`)

| Dimensão | `Ridge-Temporal` (Linha A) | **`MLD Ridge-Temporal` (Linha B)** | `BioMLP-Temporal + UDA` (Linha A) | **`MLD BioMLP + UDA` (Linha B)** |
| :--- | :---: | :---: | :---: | :---: |
| **LOSO $R^2$ / RMSE (Pers., $N=21$)** | `0,570` / `18,23°` | **`0,623` / `17,18°`** | `0,561` / `18,30°` | **`0,585` / `17,74°`** ($p=0,024$) |
| **LOSO $R^2$ / $r$ (Zero-Shot)** | `-0,983` / `0,513` *(sem UDA)* | `-0,015` / `0,593` | **`+0,052`** / `0,630` | `+0,045` / **`0,647`** |
| **LUTs / BRAM / DSPs (`xc7z020`)** | `2.422` / `7,5` / `3` | **`1.367` / `6,5` / `4`** | `1.762` / `22,5` / `6` | **`1.735` / `14,0` / `6`** |
| **Latência PL / E2E+MMIO (Zybo)** | `216,91` / `432,91 µs` | **`64,30` / `198,99 µs`** | `628,77` / `839,41 µs` | **`262,97` / `405,32 µs`** |
| **Potência PL / Energia por inf.** | `38 mW` / `8,24 µJ` | **`18 mW` / `1,16 µJ`** | `30 mW` / `18,86 µJ` | **`23 mW` / `6,05 µJ`** |
| **Erro Max em Silício vs. Golden** | `0,2695°` | **`0,0117°`** | `0,0332°` | **`0,0293°`** |
| **Total PS(ARM) + MMIO + PL** | **`7,13 ms` (140 Hz)** | `17,20 ms` (gargalo `98,8%` PS) | **`7,53 ms` (133 Hz)** | `17,41 ms` (gargalo `97,7%` PS) |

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

## 6. Perguntas Difíceis de Banca & Respostas ("Na Ponta da Língua")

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
   > Provamos a **Lei de Amdahl aplicada a SoCs biomédicos**: no silício da FPGA, o `MLD_BFM_96` reduz a entrada em **4×**, acelera a inferência na PL em até **3,37×** (`64,3 µs`, `18 mW`, `2,57%` de LUTs) e eleva o `Ridge-Temporal` ao recorde de **`R² = 0,623`** (além de vitória significativa $p=0,024$ na `BioMLP`). Porém, no sistema completo PS+PL, a extração em Python no ARM Cortex-A9 custa `17,0 ms` vs. `6,7 ms` da Linha A — demonstrando exatamente por que a Linha A já bate `100 Hz` (`7,1 ms`) hoje e justificando migrar a extração MLD-BFM para a área livre (`>96%`) da PL.
