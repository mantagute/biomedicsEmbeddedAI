# Diário de Desenvolvimento, Arquitetura de Software e Roadmap: HD-sEMG em FPGA

Este documento centraliza o histórico de evolução do projeto, a fundamentação científica e de Engenharia de Software das decisões tomadas (incluindo matrizes de *trade-offs* e alternativas descartadas) e o plano detalhado dos próximos passos rumo ao entregável final do artigo e síntese na FPGA.

---

## 1. Fase 1: Fundação e Prova de Conceito (MVP — Concluída)

### Dia 1: 14 de Setembro de 2026
**Foco:** Construção da fundação de dados, alinhamento temporal e validação matemática de regressão para 1 sujeito (`Sub001`) e 1 Grau de Liberdade (`index_z`).

* **Pacote Inicial (`emg_hls4ml_mvp/`)**:
  * `data_loading.py`, `windowing.py`, `features.py`, `dataset.py` e `run_baseline.py`.
  * Notebooks `01_inspect_sub001.ipynb`, `02_baseline_regression.ipynb` (Ridge Regression atingindo $R^2 \approx 0.89$ intra-gravação) e `03_keras_and_hls4ml.ipynb` (MLP `384 -> 32 -> 1` convertido para C++ HLS visando a Zybo Z7-20 `xc7z020clg400-1`).
* **Motivação do MVP:** Validar offline no macOS que o sincronismo entre o amplificador HD-sEMG ($2052.52\text{ Hz}$) e a câmera Vicon ($100\text{ Hz}$) produzia correlação real antes de escalar para múltiplos sujeitos, 5 dedos e síntese física no Vivado/Vitis HLS em Linux.

---

## 2. Fase 2: Expansão Científica do Artigo — Regressão Cinemática Multi-DoF sob Protocolo LOSO

### Dia 2: 04–05 de Novembro de 2026
**Foco:** Estruturação do pacote definitivo (`emg_loso_regression/`) para expandir o artigo (*"Hardware-Aware Personalized HD-sEMG Classification"*) para **regressão contínua dos ângulos dos 5 dedos** sob o protocolo **Leave-One-Subject-Out (LOSO)** com **Personalização por Transfer Learning (Head Adaptation)**.

---

### 2.1 Fundamentação Científica e Metodológica (Por que fazemos assim?)

#### A. Protocolo de Validação: LOSO Zero-Shot vs. LOSO Personalizado ($N = 21$)
| Abordagem de Validação | Como Divide os Dados | Trade-off Estatístico & Prático | Decisão no Projeto |
| :--- | :--- | :--- | :---: |
| **1. Intra-Sujeito (*Within-Subject*)** | Treina em `rep0+rep1` do Sujeito $k$ do zero; testa no `rep2` do Sujeito $k$. | Alto $R^2$ (sem variabilidade anatômica entre pessoas), mas **zero generalismo**: exige retreinar toda a rede (e ressintetizar a FPGA) para cada paciente novo. | ❌ Descartado como foco principal (usado apenas como referência de teto local) |
| **2. Split Fixo 80/20 de Sujeitos** | 17 sujeitos fixos para treino; 4 sujeitos fixos para teste. | Com $N=21$, testar em apenas 4 pessoas gera **alta variância amostral** (se cair um sujeito atípico como `Sub013`, distorce a média) e desperdiça ~20% de diversidade anatômica no treino. Só é adequado quando $N \gg 100$. | ❌ Descartado por baixo poder estatístico em $N=21$ |
| **3. Split 80/20 Misturando Janelas (*Pooled*)** | Junta janelas de todos os 21 sujeitos e sorteia 80% treino / 20% teste. | Sofre de **vazamento de sujeito (*Subject Data Leakage*)**: a rede memoriza a assinatura biométrica de cada braço no treino e infla artificialmente as métricas no teste. | ❌ Descartado (erro metodológico grave) |
| **4. LOSO Zero-Shot $\rightarrow$ LOSO Personalizado (Head-TL)** | Validação cruzada de $K=21$ folds: treina o *Backbone* em 20 sujeitos (95,2% da base); no sujeito 21 avalia (i) **Zero-Shot** direto no `rep2` e (ii) **Personalizado** calibrando só a última camada linear com `rep0+rep1` e avaliando no `rep2`. | Maximiza dados de treino, testa todos os 21 sujeitos como inéditos ($\text{Mean} \pm \text{SD}$ rigoroso) e permite que **o circuito extrator na FPGA seja fixo e universal**, trocando apenas os pesos da última camada por usuário. | ✅ **Adotado (Estado da Arte & Simetria com o Artigo)** |

#### B. Condicionamento Físico e Janelamento: O Trade-Off Software Offline vs. Hardware Real-Time
* **Duração da Janela (`150 ms` $\approx$ `308 amostras`):** Enquanto a classificação de gestos estáticos/cíclicos tolera janelas de 250 ms, **Molinari & Elias (2026, Ref. 17)** demonstraram neste exato dataset que **150 ms** é a janela ótima para regressão cinemática contínua: janelas maiores atenuam os picos de flexão em tarefas de $0.75\text{ Hz}$ (efeito passa-baixa temporal), enquanto janelas menores sofrem com a variância estocástica do EMG.
* **Filtro Passa-Alta em 20 Hz (Butterworth 4ª ordem via SOS) + Corte `5–40 s`:** Elimina artefatos mecânicos de movimentação de cabos e flutuação de linha de base ($0.5\text{–}15\text{ Hz}$) e descarta os 5 s iniciais/finais de ajuste de ritmo visual.
* **Dupla Direção Temporal (Zero-Phase vs. Causal):**
  * **Referencial Áureo de Software (`zero_phase=True`, `sosfiltfilt`):** Filtra para frente e para trás no tempo, resultando em **atraso de grupo zero (0 ms)** e fase perfeitamente alinhada à câmera Vicon. É o referencial teórico ideal para benchmark em software offline.
  * **Target Realista de FPGA (`zero_phase=False`, `sosfilt`):** Filtra apenas para frente no tempo ($y[n]$ depende apenas de $x[n], x[n-1], x[n-2]$), reproduzindo fielmente o filtro IIR Biquad em *streaming* na lógica programável.

#### C. Topologia de Rede Neural: MLP Vetorial `(384,)` vs. 2D-CNN Topográfica `(8, 8, 6)`
* Na **1D-CNN de classificação do artigo**, a primeira camada aplica uma convolução $1 \times 1$ que comprime os 128 canais em 8 canais globais, descartando a vizinhança bidimensional dos eletrodos.
* Para regredir simultaneamente os **5 Graus de Liberdade (`thumb_z`, `index_z`, `middle_z`, `ring_z`, `little_z`)**, precisamos distinguir compartimentos musculares vizinhos dentro do **Extensor Digitorum Communis (EDC, grade $8 \times 8$, canais 1–64)** e do **Flexor Digitorum Superficialis (FDS, grade $8 \times 8$, canais 65–128)**.
* Por isso, compararemos no mesmo protocolo LOSO:
  1. **Deep MLP Baseline:** Recebe o vetor achatado `(384,)` (`[RMS | MAV | WL]`).
  2. **2D-CNN Topográfica Leve:** Recebe a "imagem de ativação muscular" `(8, 8, 6)` (6 mapas espaciais $8 \times 8$: $\text{RMS}_{\text{EDC}}, \text{RMS}_{\text{FDS}}, \text{MAV}_{\text{EDC}}, \text{MAV}_{\text{FDS}}, \text{WL}_{\text{EDC}}, \text{WL}_{\text{FDS}}$), aplicando convoluções espaciais $2\times 2$ / $3\times 3$ e *Batch Normalization* (Tam et al., 2020; Guo et al., 2024; Molinari & Elias, 2026).

---

### 2.2 Status Atual da Implementação (Padrão Base-Service QI Tech + RFC-0001)

A especificação técnica completa foi consolidada na **[RFC-0001 (`emg_loso_regression/docs/ARCHITECTURE.md`)](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/docs/ARCHITECTURE.md)** e os módulos já desenvolvidos foram organizados segundo o padrão **Base-Service (`domain/`, `repositories/`, `connectors/`, `controllers/`)**:

1. **[`src/emg_loso/config.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/src/emg_loso/config.py):** Constantes físicas imutáveis (`Final`), definição dos 5 DoFs (`FINGER_DOF_COLUMNS`) e divisão oficial `CALIBRATION_REPS = (0, 1)` vs. `TEST_REPS = (2,)`.
2. **[`src/emg_loso/domain/`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/src/emg_loso/domain) (`enums.py`, `exceptions.py`, `entities.py`, `ports.py`):**
   * Taxonomias explícitas (`MotorTask`, `FrequencyCode`, `FingerDoF`, `SplitRole` e `ALLOWED_REPS_BY_ROLE`).
   * Exceções de domínio (`DomainError`, `ContractViolationError`, `InvalidSignalShapeError`, `DataLeakageViolationError`).
   * Entidades imutáveis com `@dataclass(frozen=True, slots=True)` e validação de invariantes no `__post_init__`: `SignalProcessingConfig`, `RecordingInfo`, `SubjectDataset` e `FoldPartition` (barreira programática que bloqueia vazamento entre sujeitos ou entre `rep0/1` e `rep2`).
   * Contratos formais via `typing.Protocol` (`SubjectCacheRepositoryPort` e `AdaptableRegressorPort`).
3. **[`src/emg_loso/domain/signal/`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/src/emg_loso/domain/signal) (Subsistema DSP em *Pipes & Filters*):**
   * [`filtering.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/src/emg_loso/domain/signal/filtering.py) (**Filter 1**): Síntese dos coeficientes Biquad (`design_highpass_sos`) e filtragem passa-alta de 20 Hz (`apply_highpass_filter`).
   * [`windowing.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/src/emg_loso/domain/signal/windowing.py) (**Filter 2**): Aritmética *hand-made* de sincronismo multitaxa $2052.52\text{ Hz} \leftrightarrow 100\text{ Hz}$ (`compute_causal_window_bounds`), função pura de buffer circular (`slice_windows_from_stream`) e fatiamento matricial vetorizado (`make_causal_windows_multidof`).
   * [`features.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/src/emg_loso/domain/signal/features.py) (**Filter 3**): Extração *hand-made* vetorizada no eixo temporal (`axis=1`) de `RMS`, `MAV` e `WL` (com normalização por $W-1$ *hardware-aware* para evitar saturação em `ap_fixed`), produzindo `X_flat` `(3500, 384)`.
   * [`topography.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/src/emg_loso/domain/signal/topography.py) (**Filter 4**): Remodelagem espacial bijetora *hand-made* (`flat_to_topographic_grid` e `topographic_grid_to_flat`) convertendo `(N, 384)` para o tensor channels-last `(N, 8, 8, 6)` (EDC e FDS × RMS, MAV, WL) e encadeador completo `extract_recording_representations`.
4. **[`src/emg_loso/repositories/`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/src/emg_loso/repositories) (`csv_repository.py`, `cache_repository.py`):**
   * `csv_repository.py`: Parser via expressão regular (`_RECORDING_PATTERN` $\rightarrow$ `RecordingInfo`), descoberta automática das 48 gravações dinâmicas por sujeito (`discover_subject_recordings`) e leitura rápida em `float32` sem cópia (`load_emg_array` e `load_angles_dataframe`).
   * `cache_repository.py`: Implementação do `SubjectCacheRepositoryPort` (`NpzSubjectCacheRepository`) com escrita atômica (`.tmp.npz` $\rightarrow$ `replace`), leitura segura (`allow_pickle=False`) e extração idempotente em lote (`ensure_subjects_cached`). Auditoria completa em `Kinematic_review.ods` confirmou que `Sub017_3_05_450_1` (já em `KNOWN_EXCLUDED_RECORDINGS`) é a única gravação dinâmica marcada em vermelho (`#C00000`) entre os 21 sujeitos.
5. **[`src/emg_loso/controllers/metrics.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/src/emg_loso/controllers/metrics.py):** Cálculo *hand-made* vetorizado Multi-DoF (5 dedos + média macro) para $\text{RMSE}$ ($^\circ$), $\text{MAE}$ ($^\circ$), $\text{NRMSE}$ ($\%$), $R^2$ e Correlação de Pearson ($r$), com guarda contra variância nula e equivalência numérica validada contra `scikit-learn` e `scipy.stats`.
6. **[`src/emg_loso/controllers/loso_controller.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/src/emg_loso/controllers/loso_controller.py):** Orquestrador `LosoController` (com `FeatureStandardizer` em `float32`, `FoldPartition` anti-leakage e agregação `Mean ± SD` em `LosoSummaryResult`), validado no teste de sanidade `Sub001` (`rep0+rep1 -> rep2`, 5 dedos simultâneos).
7. **[`src/emg_loso/connectors/mlp_connector.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/src/emg_loso/connectors/mlp_connector.py):** Plugin `DeepMLPRegressor` (`384 -> 64 -> 32 -> 5`, com `BatchNorm`, `ReLU`, `Dropout`) implementando `AdaptableRegressorPort`, com separação explícita de `backbone` ($f_\theta$) e `head` (`Dense(5)`) e suporte a adaptação analítica (`ridge`) ou via gradiente (`adam`).
8. **[`src/emg_loso/connectors/cnn2d_connector.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/src/emg_loso/connectors/cnn2d_connector.py):** Plugin `TopographicCNN2D` (`(8, 8, 6) -> Conv2D(16, 3x3) -> MaxPool(2x2) -> Conv2D(32, 3x3) -> GlobalAvgPool -> Dense(32) -> Dense(5)`, `6.981` parâmetros) implementando `AdaptableRegressorPort`, projetado de forma *hardware-aware* tanto para `hls4ml` quanto para exportação direta em HLS C++ modular (`ap_fixed` com *folding* de `BatchNorm`). Validado no `Sub001` (`R² = 0.763`, `RMSE = 15.07°`, `r = 0.893`).
9. **[`scripts/run_loso_benchmark.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/scripts/run_loso_benchmark.py):** Runner CLI oficial do protocolo LOSO comparando `ridge`, `mlp` e `cnn2d` (Zero-Shot vs. Head Personalization) com exportação automática de `loso_folds.csv`, `loso_per_finger.csv` e `loso_summary.json`.
10. **[`src/emg_loso/connectors/hls_export_connector.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/src/emg_loso/connectors/hls_export_connector.py):** Conector de exportação FPGA/HLS com *folding* matemático de `BatchNormalization` (erro $< 10^{-4}$ vs. Keras), simulação bit-accurate `ap_fixed<W, I>` (descobrindo que `ap_fixed<16, 8>` preserva `R² = 0.724` sem saturação dos ângulos, enquanto `<16, 6>` satura em `32°`) e geração de headers C++ (`.h`) para Vitis HLS manual.

---

## 3. Fundamentação de Engenharia de Software e Plano Arquitetural Futuro

Para elevar o projeto ao estado da arte de Engenharia de Software Científica e Sistemas Embarcados, avaliamos os padrões arquiteturais clássicos da literatura (Richards & Ford, *Fundamentals of Software Architecture*) e definimos uma **Arquitetura Híbrida em 2 Estágios: *Pipes & Filters* (para o Subsistema de Sinais) + *Microkernel / Plugin* (para o Subsistema de Modelos e Avaliação LOSO)**, organizada em 4 subpacotes de domínio.

### 3.1 Matriz de Trade-offs dos Padrões Arquiteturais de Software

| Padrão Arquitetural | Característica Principal | Prós | Contras / Por que não usar sozinho | Papel na Nossa Arquitetura |
| :--- | :--- | :--- | :--- | :--- |
| **1. Monólito Acoplado (Scripts/Notebooks)** | Código procedural sequencial em arquivos únicos. | Rápido para prototipar 1 gravação. | Alto acoplamento; propenso a *data leakage* nos 21 folds; impossível reutilizar estágios isolados para síntese HLS. | ❌ Substituído na Fase 2 |
| **2. Microsserviços Distribuídos (REST/gRPC/Docker)** | Processos independentes comunicando via rede/sockets. | Escalabilidade independente em nuvem; isolamento de deploy. | **Inviável para DSP/Treino:** serializar tensores de ~550 MB por gravação via TCP/IP destrói o throughput (vs. ponteiro *Zero-Copy* na RAM) e impede latência $<2\text{ ms}$ na borda. | ⚠️ Reservado apenas para futura API Cloud de calibração remota (Pós-Artigo) |
| **3. Event-Driven / Actor Model (ex: ROS 2 DDS)** | Nós assíncronos trocando mensagens via barramento pub/sub. | Excelente para integrar múltiplos sensores e atuadores robóticos reais. | Overhead de escalonamento desnecessário durante o treinamento offline de 21 folds e geração estática de RTL. | ⚠️ Reservado para integração futura com motores da mão protética |
| **4. *Pipes and Filters* (Dataflow Pipeline)** | Cadeia linear de transformações matemáticas puras e sem estado (*stateless*). | Modularidade matemática; testabilidade unitária; **isomorfismo 1-para-1 com `#pragma HLS DATAFLOW` e `AXI4-Stream` na FPGA**. | Não modela bem loops cíclicos com estado acumulado e bifurcação (como treinar em 20 sujeitos, congelar pesos e bifurcar em Zero-Shot vs. Personalizado). | ✅ **Estágio 1: Adotado no Subsistema `signal/`** |
| **5. *Microkernel* (Core Engine + Plugins)** | Núcleo central imutável que orquestra regras fixas e chama módulos plugáveis via contrato (Interface). | Garante que o protocolo LOSO seja 100% idêntico e livre de *leakage* para qualquer modelo; adicionar um novo modelo (MLP, 2D-CNN, TCN) exige zero alteração no Kernel. | Inadequado para o pré-processamento físico de sinal, onde a ordem das etapas (Filtrar $\rightarrow$ Janelar $\rightarrow$ Extrair) é fixa pela física. | ✅ **Estágio 2: Adotado nos Subsistemas `models/` e `evaluation/`** |

---

### 3.2 Diagramas da Arquitetura Híbrida Planejada

#### Diagrama 1 — Visão Macro: Estágio 1 (*Pipes & Filters*) + Estágio 2 (*Microkernel*)

```mermaid
flowchart TB
    subgraph CONFIG["Núcleo de Configuração Imutável (config.py)"]
        CFG["SignalProcessingConfig\n• software_reference (zero_phase=True)\n• hardware_causal (zero_phase=False)\n• 5 DoFs: thumb_z .. little_z"]
    end

    subgraph DATA_DOM["Domínio 1: Adaptadores de Dados (data/)"]
        IO["io.py\nDescoberta Regex & Leitura float32"]
        QUAL["quality.py\nFiltro Kinematic_review.ods"]
        CACHE[("cache.py\n Persistência Compacta .npz\n(71 GB CSV -> ~150 MB NPZ)")]
    end

    subgraph SIGNAL_DOM["Domínio 2: Subsistema DSP — Arquitetura Pipes & Filters (signal/)"]
        direction LR
        F1["Filter 1: filtering.py\nButterworth SOS 20 Hz"]
        F2["Filter 2: windowing.py\nSincronismo & Janela 150 ms\n(N, 308, 128)"]
        F3["Filter 3: features.py\nExtrator Vetorial Hand-Made\n[RMS | MAV | WL] -> (N, 384)"]
        F4["Filter 4: topography.py\nRemodelador Espacial 2D\nEDC & FDS -> (N, 8, 8, 6)"]
        F1 ==>|Pipe RAM| F2 ==>|Pipe RAM| F3 ==>|Pipe RAM| F4
    end

    subgraph EVAL_DOM["Domínio 3 & 4: Subsistema de IA & Validação — Arquitetura Microkernel"]
        KERNEL["KERNEL LOSO IMUTÁVEL (evaluation/loso_kernel.py)\n1. Separa Fold k (20 Treino vs. 1 Held-Out)\n2. Ajusta StandardScaler exclusivamente nos 20 sujeitos\n3. Orquestra Zero-Shot (rep2) e Head Personalization (rep0+rep1 -> rep2)\n4. Invoca evaluation/metrics.py (RMSE, NRMSE, MAE, R², Pearson r)"]

        subgraph PLUGINS["PLUGINS DE DEEP LEARNING (models/ — Contrato BaseAdaptableModel)"]
            P_BASE["Interface: BaseAdaptableModel\n+ fit_backbone(X_tr, y_tr)\n+ predict(X)\n+ freeze_and_adapt_head(X_cal, y_cal)"]
            P_MLP["Plugin 1: DeepMLPRegressor\nConsome X_flat (N, 384)"]
            P_CNN["Plugin 2: TopographicCNN2D\nConsome X_grid (N, 8, 8, 6)"]
            P_BASE -.-> P_MLP & P_CNN
        end

        KERNEL <==>|Contrato Estrito| P_BASE
    end

    CFG -.-> IO & SIGNAL_DOM & KERNEL
    IO & QUAL --> F1
    F3 & F4 --> CACHE
    CACHE ==> KERNEL
```

---

#### Diagrama 2 — Anatomia Interna do *Microkernel* LOSO em 1 Fold (Prevenção de *Data Leakage*)

Este diagrama fundamenta matematicamente por que nossa execução do protocolo LOSO é à prova de vazamento de informação entre treino, calibração e teste:

```mermaid
sequenceDiagram
    autonumber
    participant Cache as Cache (.npz dos 21 Sujeitos)
    participant Kernel as LOSOKernel (Fold k = 1..21)
    participant Scaler as StandardScaler (Isolado)
    participant Plugin as ModelPlugin (MLP ou 2D-CNN)
    participant Metrics as Avaliador (metrics.py)

    Cache->>Kernel: Carrega Sujeitos {1..21} \ {k} (20 Sujeitos de Treino)
    Cache->>Kernel: Carrega Sujeito Held-Out k (Separado em rep0+rep1 e rep2)
    
    Note over Kernel,Scaler: BARREIRA DE ISOLAMENTO 1 (Sem Subject Leakage)
    Kernel->>Scaler: fit_transform(X_train_20_sujeitos)
    Kernel->>Scaler: transform(X_k_calib [rep0+rep1]) e transform(X_k_test [rep2])
    
    Note over Kernel,Plugin: FASE 1: Treinamento Generalista (Fábrica)
    Kernel->>Plugin: fit_backbone(X_train_scaled, Y_train_20_sujeitos)
    
    Note over Kernel,Metrics: AVALIAÇÃO A: Zero-Shot (Plug-and-Play sem calibração)
    Kernel->>Plugin: predict(X_k_test_rep2) [Com cabeça original dos 20 sujeitos]
    Plugin-->>Metrics: Registra RMSE, NRMSE, MAE, R², Pearson r (Zero-Shot)
    
    Note over Kernel,Plugin: FASE 2: Personalização (Head Transfer Learning)
    Kernel->>Plugin: freeze_backbone() [Trava extrator f_θ para hardware]
    Kernel->>Plugin: adapt_linear_head(X_k_calib [rep0+rep1], Y_k_calib)
    
    Note over Kernel,Metrics: AVALIAÇÃO B: Personalizado (Pós-Calibração em rep0+rep1)
    Kernel->>Plugin: predict(X_k_test_rep2) [Mesmo rep2 intocado!]
    Plugin-->>Metrics: Registra RMSE, NRMSE, MAE, R², Pearson r (Personalizado)
```

---

#### Diagrama 3 — Isomorfismo entre o *Pipes & Filters* em Software e o Hardware na FPGA (Zynq XC7Z020 / ZCU104)

Cada módulo da pasta `signal/` e `models/` foi projetado para possuir correspondência direta com os blocos físicos do SoC Zynq:

```mermaid
flowchart LR
    subgraph SW["Visão Software (Python — emg_loso)"]
        S1["filtering.py\n(SOS Biquad 2x6)"] --> S2["windowing.py\n(Buffer Circular 308x128)"]
        S2 --> S3["features.py + topography.py\n(RMS, MAV, WL -> 8x8x6)"]
        S3 --> S4["models/ (Backbone Congelado)\n+ Cabeça Linear Adaptada (W, b)"]
    end

    subgraph HW["Visão Hardware Embarcado (Zynq PS + PL via AXI4-Stream)"]
        H1[" Condicionamento IIR\n(PS C++ ou PL DSP)"] ==>|FIFO| H2["BRAM Ring Buffer\n(Janela Deslizante 150 ms)"]
        H2 ==>|Stream| H3["Acumuladores em Ponto Fixo\n(Soma de |x|, x², |Δx|)"]
        H3 ==>|AXI-DMA| H4["Acelerador HLS na PL (f_θ Fixo)\n+ Pesos (W, b) em Registradores AXI-Lite"]
    end

    S1 -.->|Mesmos 12 Coefs| H1
    S2 -.->|Mesma Aritmética de Índices| H2
    S3 -.->|Mesma Ordem de Memória| H3
    S4 -.->|Tradução via hls4ml / Vitis HLS| H4
```

---

### 3.3 Filosofia de Implementação: Biblioteca de Mercado vs. *Hand-Made*

Para cada componente do sistema, aplicamos uma regra clara de engenharia: **usar bibliotecas consolidadas onde há algoritmos numéricos complexos de baixo nível em C/Fortran, e escrever código *hand-made* explícito onde precisamos de transparência matemática, controle exato de memória e tradução direta para hardware (C++/HLS)**.

| Componente | Escolha: Biblioteca ou *Hand-Made*? | Justificativa Técnica e Trade-off |
| :--- | :---: | :--- |
| **Leitura de CSVs de 70 MB (`io.py`)** | **Biblioteca** (`pandas.read_csv` Engine C) $\rightarrow$ `np.ndarray` | O parser C do Pandas lê 70 MB em ~0,3 s vs. ~3,5 s do `np.loadtxt`. Convertemos imediatamente para `float32` (`copy=False`) descartando o DataFrame para não gastar RAM. |
| **Projeto do Filtro Butterworth (`filtering.py`)** | **Biblioteca** (`scipy.signal.butter` com `output='sos'`) | Calcular transformação bilinear com *pre-warping* e fatoração de polinômios em seções de 2ª ordem no SciPy evita instabilidade numérica de polos próximos a $z=1$ ($f_c/f_s \approx 0.0097$). |
| **Sincronismo Multitaxa $2052.52\text{ Hz} \leftrightarrow 100\text{ Hz}$ (`windowing.py`)** | ***Hand-Made*** (Aritmética explícita de ponteiros em NumPy) | Bibliotecas de reamostragem (`scipy.signal.resample`) inventam amostras por interpolação FFT e distorcem bordas. Calcular $n_{\text{end}} = \text{round}(t_k \cdot f_s)$ na mão lê amostras reais intocadas e replica um buffer circular de hardware. |
| **Fatiamento das 3.500 Janelas (`windowing.py`)** | ***Hand-Made*** (Grade de índices 2D via *Broadcasting*) | Geradores prontos (`keras.utils.timeseries_dataset_from_array`) escondem o mapeamento temporal. Um loop `for` em Python aloca 3.500 *slices* por arquivo. A matriz `start[:, None] + offsets[None, :]` fatia tudo em uma única chamada C. |
| **Extração de RMS, MAV e WL (`features.py`)** | ***Hand-Made*** (Reduções matriciais vetorizadas no `axis=1`) | Pacotes como `tsfresh` calculam centenas de estatísticas irrelevantes com alto custo de CPU. Escrever as 3 equações vetorizadas na mão permite normalizar a escala do `WL` (dividindo por $W-1$) para evitar *overflow* em ponto fixo `ap_fixed<16,6>` na FPGA! |
| **Mapeamento Topográfico `(N, 8, 8, 6)` (`topography.py`)** | ***Hand-Made*** (`reshape(N, 6, 8, 8).transpose(0, 2, 3, 1)`) | Garante controle absoluto sobre o layout de memória (*row-major*) das matrizes EDC (canais 1–64) e FDS (canais 65–128), com verificação matemática reversível (`assert_topography_bijective`). |
| **Adaptação da Cabeça Linear no LOSO (`models/`)** | **Híbrido** (*Hand-Made* Closed-Form Ridge / Cholesky + Fine-Tuning via Gradiente) | Como a última camada da rede de regressão é puramente linear ($\hat{\mathbf{Y}} = \mathbf{H}\mathbf{W} + \mathbf{b}$, onde $\mathbf{H} = f_\theta(\mathbf{X})$), podemos adaptar a cabeça tanto via descida de gradiente (Keras/PyTorch) quanto em **forma fechada analítica exata** ($\mathbf{W} = (\mathbf{H}^T\mathbf{H} + \lambda \mathbf{I})^{-1}\mathbf{H}^T\mathbf{Y}$) em milissegundos! |

---

### 3.4 Plano Detalhado das Próximas Etapas de Desenvolvimento

Abaixo está o roteiro passo a passo que seguiremos, validando cada bloco antes de avançar para o próximo:

#### Passo 1 — Reorganização Modular e Conclusão do Subsistema `signal/` (*Pipes & Filters*)
1. **Separar responsabilidades de `io.py` e `windowing.py` nos subpacotes `data/` e `signal/`:**
   * `src/emg_loso/data/io.py`
   * `src/emg_loso/signal/filtering.py`
   * `src/emg_loso/signal/windowing.py`
2. **Construir `src/emg_loso/signal/features.py` (*Hand-Made*):**
   * Implementar `compute_rms`, `compute_mav`, `compute_wl` (com opção `scale_wl=True` dividindo pelo número de diferenças $W-1$ para manter `WL` na mesma faixa numérica de `RMS` e `MAV`, essencial para quantização uniforme em FPGA).
3. **Construir `src/emg_loso/signal/topography.py` (*Hand-Made*):**
   * Implementar `flat_to_topographic_grid(X_flat) -> (N, 8, 8, 6)` e sua inversa exata `topographic_grid_to_flat(X_grid) -> (N, 384)`, provando matematicamente que nenhum canal foi embaralhado.

#### Passo 2 — Camada de Qualidade (`quality.py`) e Cache Compacto (`cache.py`) no Subsistema `data/`
1. **Filtro de Qualidade (`src/emg_loso/data/quality.py`):**
   * Inspecionar a planilha oficial `Kinematic_review.ods` para catalogar gravações marcadas como inválidas (cor vermelha / perda severa de marcadores Vicon) além da `Sub017_3_05_450_1`.
2. **Motor de Cache por Sujeito (`src/emg_loso/data/cache.py`):**
   * Ler os CSVs brutos de um sujeito (no disco local para `Sub001` ou no SSD externo para `Sub001..Sub021`), passar pelo pipeline `signal/` e salvar um único arquivo comprimido `SubXXX.npz` contendo:
     * `X_flat`: `(N_total, 384)` em `float32`
     * `y_angles`: `(N_total, 5)` em `float32`
     * `rep_ids`: `(N_total,)` em `int8` (`0, 1` para calibração; `2` para teste)
     * `task_ids`: `(N_total,)` em `int8` (`1..8`)
     * `freq_codes`: `(N_total,)` em `int8` (`50` ou `75`)
   * **Justificativa:** Reduz o dataset de **~71 GB de CSVs em texto** para **~150 MB binários**, permitindo carregar os 21 sujeitos na RAM em **menos de 2 segundos** durante os experimentos de Deep Learning!

#### Passo 3 — Subsistema `evaluation/`: Parâmetros Científicos (`metrics.py`) e Kernel LOSO (`loso_kernel.py`)
1. **Métricas de Regressão Contínua (`src/emg_loso/evaluation/metrics.py`):**
   * Cálculo *hand-made* vetorizado por dedo (5 DoFs) e global (média dos dedos ativos):
     * $\text{RMSE}$ (em graus $^{\circ}$) e $\text{MAE}$ (em graus $^{\circ}$).
     * $\text{NRMSE}$ (normalizado pela excursão $\max(y) - \min(y)$, em $\%$).
     * $R^2$ (Coeficiente de Determinação) e $r$ de Pearson (correlação de fase/forma de onda).
2. **Núcleo do Microkernel (`src/emg_loso/evaluation/loso_kernel.py`):**
   * Implementa o loop de $K$ sujeitos (podendo rodar um teste rápido de sanidade intra-sujeito no `Sub001` ou o LOSO completo nos 21 sujeitos) e coleta os resultados em tabelas estruturadas ($\text{Mean} \pm \text{SD}$).

#### Passo 4 — Subsistema `models/`: Plugins de Deep Learning (`base.py`, `mlp.py`, `cnn2d.py`)
1. **Contrato do Plugin (`src/emg_loso/models/base.py`):**
   * Define a classe abstrata `BaseAdaptableModel` exigindo separação explícita entre `backbone` ($f_\theta$) e `head` ($W, \mathbf{b}$).
2. **Plugin 1 — `DeepMLPRegressor` (`src/emg_loso/models/mlp.py`):**
   * Entrada `(384,)` $\rightarrow$ Camadas Densas com `BatchNorm`, `ReLU` e `Dropout` $\rightarrow$ Espaço Latente $\mathbb{R}^D$ $\rightarrow$ Cabeça Linear `(5,)`.
3. **Plugin 2 — `TopographicCNN2D` (`src/emg_loso/models/cnn2d.py`):**
   * Entrada `(8, 8, 6)` $\rightarrow$ `BatchNorm` na entrada (Tam et al., 2020) $\rightarrow$ Convoluções Espaciais 2D ($3\times 3$ / Depthwise-Separable) preservando a topografia das matrizes EDC e FDS $\rightarrow$ Espaço Latente $\mathbb{R}^D$ $\rightarrow$ Cabeça Linear `(5,)`.
4. **Duas Estratégias de Adaptação da Cabeça (`Head Personalization`):**
   * Permitir recalibrar a última camada com `rep0 + rep1` tanto via **Fine-Tuning por Gradiente (Adam)** quanto via **Solução Analítica Fechada (Ridge Regression sobre as ativações latentes $f_\theta(X)$)** — que encontra o ótimo global convexo instantaneamente sem hiperparâmetros de *learning rate*!

#### Passo 5 — Geração dos Resultados do Artigo e Exportação FPGA (`hls4ml`)
1. Tabelas comparativas Zero-Shot vs. Personalizado (equivalente à Tabela II do artigo) e gráficos de ganho por participante (equivalente à Figura 2) e curvas temporais reais vs. preditas dos 5 dedos.
2. Conversão do modelo treinado para ponto fixo (`fixed<16,6>`, `fixed<12,4>`, `fixed<8,4>`) e extração dos relatórios de síntese para a Zybo Z7-20.


---

## 4. Fase 3: Resultados Oficiais LOSO ($N=21$), Lições de FPGA e Evolução com Viés Biomédico (Nov–Dez 2026)

### 4.1 Benchmark Completo dos 21 Sujeitos (Linha de Base / Estudo de Ablação)

Todos os 21 sujeitos (`Sub001`–`Sub021`) foram extraídos do SSD externo para cache local causal (`data/cache_hw_causal/*.npz`, `4,7 GB`, excluindo `Sub017_3_05_450_1`) e avaliados no protocolo **LOSO ($K=21$ folds, 5 dedos simultâneos)** via [`scripts/run_loso_benchmark.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/scripts/run_loso_benchmark.py). As tabelas e figuras oficiais (300 DPI, PNG/PDF) foram geradas em `emg_loso_regression/results/figures/` por [`scripts/plot_loso_results.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/scripts/plot_loso_results.py).

| Modelo | Regime | RMSE (°) | NRMSE (%) | MAE (°) | $R^2$ | Pearson $r$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Ridge (Linear)` | Zero-Shot | `32.60 ± 11.24` | `26.88 ± 9.05` | `25.47 ± 7.55` | `-0.889 ± 1.705` | `0.499 ± 0.186` |
| `DeepMLP (128-64)` | Zero-Shot | `26.44 ± 5.44` | `21.70 ± 5.13` | `20.65 ± 4.03` | `-0.138 ± 0.791` | `0.603 ± 0.187` |
| `TopographicCNN2D (GAP)` | Zero-Shot | `26.44 ± 3.93` | `21.66 ± 5.15` | `20.99 ± 3.83` | `-0.121 ± 0.848` | `0.599 ± 0.127` |
| `Ridge (Linear)` | Personalizado | `18.44 ± 4.81` | `14.44 ± 2.78` | `13.98 ± 2.52` | `0.560 ± 0.175` | `0.801 ± 0.055` |
| `DeepMLP (128-64)` | Personalizado | `18.57 ± 3.40` | `14.66 ± 1.83` | `13.95 ± 2.02` | `0.552 ± 0.113` | `0.788 ± 0.041` |
| `TopographicCNN2D (GAP)` | Personalizado | `20.09 ± 3.02` | `15.90 ± 1.63` | `15.23 ± 2.02` | `0.480 ± 0.088` | `0.738 ± 0.044` |

**Achados científicos e de engenharia registrados para o artigo:**
1. **Reprodução do *Thumb Penalty* (Molinari & Elias, 2026 §17.3):** No regime personalizado, os dedos com maior SNR sob as matrizes EDC/FDS lideram — `middle_z` (`DeepMLP`: $R^2 = 0.670 \pm 0.085$, $r = 0.830$) e `ring_z` (`Ridge`: $R^2 = 0.656 \pm 0.229$, $r = 0.839$) — enquanto `thumb_z` apresenta o menor desempenho ($R^2 = 0.308$ no `Ridge`, $0.274$ na `DeepMLP`) por depender de musculatura tenar/intrínseca fora da grade do antebraço.
2. **Ganho em Zero-Shot e Estabilidade:** Tanto `DeepMLP` quanto `TopographicCNN2D` reduziram o RMSE Zero-Shot em **$-6.16^\circ$** e elevaram o $R^2$ em **$+0.768$** frente ao `Ridge`, reduzindo fortemente a variância inter-sujeitos (inclusive no outlier `Sub019`, que saltou de $R^2 = -0.116$ no `Ridge` para $+0.260$ na `DeepMLP` e $+0.382$ na `CNN2D`).
3. **Qualidade de Dados e Engenharia de Execução:**
   * A varredura nos `3.524.500` exemplos revelou `4/168.000` janelas com `NaN` em `y_angles` no `Sub010` (`task 7, rep 2`, compatível com 40 ms de oclusão de marcadores Vicon), tratadas sem cópia via `_filter_finite_rows` em [`loso_controller.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/src/emg_loso/controllers/loso_controller.py).
   * Para rodar 21 folds de `3,36M` amostras sem estourar 16 GB de RAM (`exit code 137`), o runner passou a executar cada fold em **subprocesso isolado** com **checkpoint atômico em JSON** (`results/<modelo>/folds/`), `FeatureStandardizer(..., inplace=True)` e equações normais em blocos no `_RidgeBaseline`.

---

### 4.2 Quantização Bit-Accurate e Decisão por Vitis HLS Manual (sem `hls4ml`)

Através do conector [`hls_export_connector.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/src/emg_loso/connectors/hls_export_connector.py), validamos a trilha direta para FPGA:

* **Equivalência do *BatchNormalization Folding*:** erro máximo absoluto entre `Keras` e inferência *folded* em NumPy puro de `6.87e-05` (`DeepMLP`) e `8.01e-05` (`TopographicCNN2D`).
* **Achado Crítico de Faixa Dinâmica (`ap_fixed<16, 6>` vs. `ap_fixed<16, 8>`):**
  * Em `ap_fixed<16, 6>` (`[-32, +32)`), embora nenhum peso tenha saturado (`max_w = 23.30`), as ativações/saídas angulares (que atingem $\sim 120^\circ$) saturaram em $32^\circ$, derrubando o $R^2$ de `0.7218` (`float32`) para **`0.3048`** (`RMSE = 25.30°`).
  * Em **`ap_fixed<16, 8>`** (`[-128, +128)`), o modelo manteve **`R² = 0.7239` (`RMSE = 16.10°`)** — **0% de degradação** frente ao `float32`.
* **Decisão por HLS C++ Manual:** Conforme as lições de `embeddedAIStudyNotes.md`, geradores automáticos como `hls4ml` tendem a criar RTL genérico com consumo excessivo de DSPs/BRAMs em FPGAs restritas (Zybo Z7-20). Construímos o kernel C++ modular e sintetizável em [`hls/topographic_cnn2d.hpp`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/hls/topographic_cnn2d.hpp), [`hls/topographic_cnn2d.cpp`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/hls/topographic_cnn2d.cpp) e [`hls/tb_topographic_cnn2d.cpp`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/hls/tb_topographic_cnn2d.cpp) com acumuladores `ap_fixed<32, 16>` e `#pragma HLS PIPELINE II=1`.

---

### 4.3 Tomada de Decisão Estratégica (Dezembro/2026): Viés Biomédico Aplicado na Regressão (`BioMLP`)

**Contexto Estratégico para o Artigo:**
* O problema de **classificação discreta de gestos** em HD-sEMG já apresenta teto saturado ($>95\text{–}99\%$ de acurácia e latência sub-ms com modelos simples). O verdadeiro diferencial científico e clínico está na **regressão cinemática contínua Multi-DoF**, integrando **viés indutivo biomédico** diretamente na arquitetura (em diálogo com a abordagem fisiológica de Molinari & Elias, 2026).

**Diagnóstico Empírico que Fundamenta o Próximo Passo:**
1. **Prova negativa do `GlobalAveragePooling2D`:** A `TopographicCNN2D` atingiu `R² = 0.763` intra-sujeito (`Sub001`), mas caiu para `0.480` no LOSO personalizado (abaixo de `Ridge` `0.560` e `DeepMLP` `0.552`). O motivo é fisiológico: o `GAP` impõe invariância à translação e apaga a localização espacial $4\times 4$ dos compartimentos musculares, quando no antebraço **a posição espacial é a identidade anatômica do dedo**.
2. **Por que evoluir a `DeepMLP` com Viés Biomédico (`BioMLPRegressor`):**
   * A `DeepMLP` já entrega o melhor compromisso entre **estabilidade inter-sujeitos (`SD R² = 0.113`)**, **ganho de Zero-Shot** e **simplicidade em FPGA** (100% blocos `Dense -> BN -> ReLU`, sem custo de *line buffers* de `Conv2D`).
   * Podemos injetar dois vieses biomédicos de alto impacto **reaproveitando 100% do cache `.npz` atual (sem reconectar o SSD) e sem alterar o núcleo `LosoController`**:
     1. **Viés Anatômico — `Dual-Stream` Agonista/Antagonista (`EDC` vs. `FDS`):** Em vez de misturar os 384 atributos na entrada, separar explicitamente o **Ramo Extensor (`EDC`, 192 features, canais 0–63)** e o **Ramo Flexor (`FDS`, 192 features, canais 64–127)** em sub-redes densas paralelas antes da fusão (`Concat -> Dense(64) -> RegressionHead(5)`), preservando a topografia de cada grupo muscular.
     2. **Viés Biomecânico Temporal — Atraso Eletromecânico (EMD) e Inércia Cinemática:** Em vez de regredir cada janela de `150 ms` isoladamente (`x(t) -> y(t)`), fornecer contexto causal curto das janelas recentes (`[x(t), x(t-\Delta), ...]` respeitando estritamente fronteiras de gravação de `3.500` amostras) para capturar velocidade de recrutamento, histerese (flexão vs. extensão) e suavidade inercial dos dedos — implementável na FPGA com apenas um pequeno *shift register* em BRAM.
3. **Papel na Narrativa do Artigo (Estudo de Ablação):**
   * `Ridge` (`0.560`) $\rightarrow$ `DeepMLP` (`0.552`, menor SD e melhor Zero-Shot) $\rightarrow$ `CNN2D + GAP` (`0.480`, demonstração empírica da perda espacial por GAP) $\rightarrow$ **`BioMLP` (`Dual-Stream EDC/FDS` + Contexto Temporal Causal)**, medindo passo a passo o ganho real de cada viés biomédico sob a mesma régua LOSO e mantendo compatibilidade direta com `ap_fixed<16, 8>` na FPGA.


---

### 4.4 Fluxo Experimental Controlado (Checkpoints 1 e 2 — Viés Anatômico + Temporal Causal)

Seguindo a estratégia de validação em checkpoints rápidos (`Sub001` intra-sujeito + Mini-LOSO de 3 folds: `Sub001`, `Sub002`, `Sub003`, `epochs=20`, `batch_size=1024`) antes de escalar para 21 folds, implementamos:
- [`src/emg_loso/connectors/biomlp_connector.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/src/emg_loso/connectors/biomlp_connector.py): `BioMLPRegressor` com **Dual-Stream Anatômico (`EDC` 192 × `FDS` 192)** e suporte a múltiplos blocos temporais (`n_temporal_blocks`).
- [`src/emg_loso/domain/signal/temporal.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/src/emg_loso/domain/signal/temporal.py): filtro puro *Pipes & Filters* com `find_recording_segments`, `build_causal_lag_features`, `apply_causal_ema` e `build_causal_ema_and_velocity`, garantindo **zero vazamento temporal entre gravações** e isomorfismo com *shift register* em BRAM na FPGA.

#### Tabela Comparativa dos Checkpoints 1 e 2 (Execução Paralela)

| Experimento | Parâmetros (vs. DeepMLP) | `Sub001` Intra-Sujeito ($R^2$ / RMSE / $r$) | Mini-LOSO 3 Folds Pers. ($R^2$ / RMSE / $r$) |
| :--- | :---: | :---: | :---: |
| `DeepMLP(128-64)` *(baseline)* | `58.437` (`0%`) | `0.7438` / `15.08°` / `0.9087` | `0.629 ± 0.047` / `17.10°` / `0.830` |
| **CP1 — `BioMLP(b64-f64)`** *(Dual-Stream EDC/FDS)* | `33.861` (`-42%`) | `0.7578` / `14.97°` / `0.9108` | `0.623 ± 0.044` / `17.23°` / `0.828` |
| **CP2 Exp A — `EMA(0.15) + Vel(50ms)` `BioMLP(b32-f48)`** | `28.341` (`-51%`) | **`0.7783` / `14.37°` / `0.9143`** | `0.617 ± 0.070` / `17.38°` / `0.824` |
| **CP2 Exp B — `Lags(50,100ms)` `BioMLP(b24-f48)`** | `30.581` (`-48%`) | `0.7524` / `15.07°` / `0.9131` | **`0.627 ± 0.030`** / `17.30°` / **`0.830`** |
| **CP2 Exp C — `EMA(0.15)` `BioMLP(b32-f48)`** | **`16.053` (`-73%`)** | `0.7472` / `15.51°` / `0.9004` | `0.578 ± 0.042` / `18.26°` / `0.804` |

**Conclusões do Checkpoint 2:**
1. **Eficiência Hardware-Acurácia Comprovada:** `Exp B` (`Lags 50/100ms`, `30.581` params, **-48% parâmetros**) iguala a `DeepMLP` no Mini-LOSO (`0.627` vs `0.629`, $r = 0.830$) cortando o desvio padrão de `0.047` para **`0.030`**.
2. **Prova do Ganho Biomecânico Temporal (EMD + Velocidade):** `Exp A` (`EMA + Velocidade Δ50ms`, **-51% parâmetros**) atingiu o **maior $R^2$ intra-sujeito de todo o projeto (`0.7783`, `RMSE = 14.37°`, `r = 0.9143`)**, superando inclusive a `TopographicCNN2D` (`0.7630`).
3. **Próximo Teste Focal (antes do Checkpoint 3 de Hardware):** Verificar o ganho ao combinar `Exp A/B` mantendo `fusion_units=64` (mesma dimensão latente da `DeepMLP` para não estrangular a cabeça linear no LOSO) + suavização causal biomecânica (`apply_causal_ema`) na saída cinemática predita.


#### Checkpoint 2B — Desbloqueio da Capacidade Latente (`fusion_units=64`) + Filtro Causal na Saída (`OutEMA`)

Testamos `Exp A (EMA+Vel)` e `Exp B (Lags 50/100ms)` restaurando `fusion_units=64` (mesma dimensão latente da `DeepMLP` para a cabeça linear) e avaliando a saída bruta vs. suavização causal biomecânica (`apply_causal_ema`, 2 multiplicadores em FPGA) no mesmo Mini-LOSO de 3 folds (`Sub001`, `Sub002`, `Sub003`):

| Configuração | Parâmetros (vs. DeepMLP) | Mini-LOSO Pers. $R^2$ | RMSE (°) | Pearson $r$ |
| :--- | :---: | :---: | :---: | :---: |
| `DeepMLP(128-64)` *(baseline)* | `58.437` (`0%`) | `0.6290 ± 0.047` | `17.10°` | `0.8300` |
| `CP2B-A` (`EMA+Vel`, `b32-f64`, Raw) | `29.509` (`-50%`) | `0.6292 ± 0.052` | `17.21°` | `0.8303` |
| `CP2B-A` (`EMA+Vel`, `b32-f64`, `OutEMA 0.25`) | `29.509` (`-50%`) | `0.6293 ± 0.046` | `17.25°` | `0.8292` |
| **`CP2B-B` (`Lags 50/100ms`, `b24-f64`, Raw)** | **`31.493` (`-46%`)** | **`0.6453 ± 0.038`** | **`16.82°`** | **`0.8349`** |
| **`CP2B-B` (`Lags 50/100ms`, `b24-f64`, `OutEMA 0.25`)** | **`31.493` (`-46%`)** | **`0.6501 ± 0.035`** | **`16.73°`** | **`0.8370`** |
| `CP2B-B` (`Lags 50/100ms`, `b24-f64`, `OutEMA 0.15`) | `31.493` (`-46%`) | `0.6393 ± 0.033` | `17.02°` | `0.8303` |

**Decisão Go/No-Go (Checkpoint 2B Aprovado ✅):**
- A arquitetura **`BioMLP-Temporal` (`Dual-Stream EDC/FDS` `b24-f64` + `Lags causais 50/100ms` + `OutEMA α=0.25`)** superou a `DeepMLP` em **todas as métricas** (`+0.021` em $R^2$, `-0.37°` em RMSE, `+0.007` em Pearson $r$ e `-25%` no desvio padrão inter-sujeitos) utilizando **46% menos parâmetros** (`31.493` vs. `58.437`).
- O trade-off físico de `OutEMA`: `α = 0.25` (~30 ms de constante de tempo a 100 Hz) remove *jitter* estocástico sem distorcer a fase do movimento (`0.5–0.75 Hz`), enquanto `α = 0.15` (~57 ms) já começa a introduzir atraso de fase.


#### Etapa 1 — Duelo Justo (Fronteira de Pareto no Mini-LOSO de 3 Folds)

Para separar o ganho do sinal temporal (`Lags 50/100ms + OutEMA 0.25`) do ganho arquitetural, avaliamos os 3 paradigmas no mesmo Mini-LOSO (`Sub001`, `Sub002`, `Sub003`):

| Modelo | Parâmetros | Mini-LOSO ZS $R^2$ / RMSE | Mini-LOSO Pers. $R^2$ | Pers. RMSE (°) | Pers. $r$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. `Ridge-Temporal`** *(Lags 50/100ms + OutEMA 0.25)* | `5.765` | `-1.114 ± 1.001` / `37.55°` | `0.6276 ± 0.069` | `17.50°` | `0.8360` |
| **2. `DualStream-CNN2D (no-GAP)`** *(EDC/FDS + OutEMA 0.25)* | `13.101` | `-0.370 ± 0.491` / `30.88°` | `0.5745 ± 0.072` | `18.37°` | `0.7988` |
| **3. `BioMLP-Temporal`** *(EDC/FDS + Lags 50/100ms + OutEMA 0.25)* | `31.493` | `~-0.35` / `~30.2°` | **`0.6501 ± 0.035`** | **`16.73°`** | **`0.8370`** |

**Conclusão do Gate da Etapa 1 (Aprovado ✅):**
- **`BioMLP-Temporal`** domina a fronteira de Pareto: maior $R^2$ personalizado (`0.6501`), menor RMSE (`16.73°`), menor variância inter-sujeitos (`±0.035`, metade do `Ridge-Temporal`), Zero-Shot competitivo e arquitetura 100% `Dense -> BN -> ReLU` + `OutEMA (>> 2)` ideal para Vitis HLS.
- **`Ridge-Temporal` (`5.765` params)** complementa a fronteira como o extremo de menor custo de hardware (porém sem capacidade Zero-Shot).
- **`DualStream-CNN2D (no-GAP)` (`13.101` params)** confirmou a recuperação ao remover o `GAP` (`0.5745` vs. `0.480`), mas ficou abaixo dos outros dois na personalização e com maior custo de controle 2D em HLS.


#### Etapa 3 — Validação Hardware-Aware no PC (*BN Folding* + Simulação `ap_fixed<W, I>`)

Validamos os dois modelos vencedores da Fronteira de Pareto em [`hls_export_connector.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/src/emg_loso/connectors/hls_export_connector.py) sobre `Sub001` (`Lags 50/100ms + OutEMA α=0.25`):

| Modelo | Erro Máx. BN Folding | Precisão | Saturação (`max_w`) | $R^2$ | RMSE (°) |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **`BioMLP-Temporal`** | `8.39e-05` | `float32` | — | `0.7061` | `16.77°` |
| **`BioMLP-Temporal`** | `8.39e-05` | **`ap_fixed<16, 8>`** | `0 / 31.157` (`3.07`) | **`0.7018`** | **`16.86°`** |
| **`BioMLP-Temporal`** | `8.39e-05` | **`ap_fixed<18, 8>`** | `0 / 31.157` (`3.07`) | **`0.7058`** | **`16.78°`** |
| **`Ridge-Temporal`** | `0.00e+00` | `float32` | — | `0.6085` | `19.98°` |
| **`Ridge-Temporal`** | `0.00e+00` | **`ap_fixed<16, 8>`** | `0 / 5.765` (`64.19`) | **`0.6106`** | **`19.93°`** |

**Raciocínio de Co-Design Biomédica–Silício (Etapa 3 Aprovada ✅):**
1. **Eliminação completa da `BatchNormalization` (*BN Folding*):** Na FPGA, `BatchNorm` exigiria divisões e raízes quadradas caras em LUTs/latência. Fundir $(\gamma, \beta, \mu, \sigma^2)$ diretamente em $(W, b)$ produz erro máximo de `8.39e-05` ($< 0.0001^\circ$) frente ao Keras, reduzindo a inferência a operações puras de `MAC + ReLU`.
2. **Faixa dinâmica de pesos (`max_w = 3.07` no `BioMLP` vs. `64.19` no `Ridge`):** No modelo linear (`Ridge`), uma única matriz precisa mapear features padronizadas (`[-3, +3]`) diretamente para ângulos de até `120°`, forçando pesos de até `64.19` (exigindo $\ge 8$ bits inteiros). No `BioMLP`, a normalização interna e a distribuição em camadas mantêm todos os `31.157` pesos em `[-3.07, +3.07]` (faixa dinâmica **20× menor**), garantindo maior estabilidade à quantização e viabilizando esquemas de precisão mista no futuro.
3. **Ponto ótimo de silício em `ap_fixed<18, 8>` (Xilinx DSP48E1/E2):** Em `ap_fixed<16, 8>` (passo $2^{-8} \approx 0.0039$), a propagação em 3 camadas do `BioMLP` custa `0.09°` de RMSE (`16.77° -> 16.86°`). Ao adicionar apenas 2 bits fracionários (`ap_fixed<18, 8>`, passo $2^{-10} \approx 0.00098$), o erro cai para **`0.01°`** (`R² = 0.7058` vs. `0.7061`). Como os blocos físicos **DSP48E1 (Zybo Z7-20, `25×18` bits)** e **DSP48E2 (ZCU104, `27×18` bits)** aceitam nativamente até `18` bits sem instanciar DSP extra, `ap_fixed<18, 8>` recupera a precisão de `float32` com **custo zero de DSPs adicionais**.
4. **Co-design do `OutEMA (α = 0.25)` sem multiplicadores:** Biomecanicamente, $\alpha = 0.25$ (~30 ms de constante de tempo a 100 Hz) modela a inércia articular sem defasar movimentos de `0.5–0.75 Hz`. Digitalmente, como $0.25 = 2^{-2}$, a recorrência $y[t] = y[t-1] + ((y_{\text{raw}}[t] - y[t-1]) \gg 2)$ usa **zero multiplicadores DSP** (apenas subtrator, *bit-shift* `>> 2`, somador e 5 registradores).


#### Etapa 4 — Benchmark Oficial LOSO ($N = 21$ Sujeitos): Ablação Completa dos 5 Modelos

Concluímos os 21 folds oficiais de **`Ridge-Temporal`** (`results/ridge_temporal/`, `1163.7s`) e **`BioMLP-Temporal`** (`results/biomlp_temporal/`, `4785.4s`), consolidando a tabela final em `emg_loso_regression/results/figures/table_summary.md`:

| Modelo | Parâmetros | Zero-Shot $R^2$ / RMSE | Personalizado $R^2$ | Pers. RMSE (°) | Pers. MAE (°) | Pers. $r$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Ridge (Linear)` | `1.925` | `-0.889 ± 1.705` / `32.60°` | `0.560 ± 0.175` | `18.44 ± 4.81` | `13.98 ± 2.52` | `0.801 ± 0.055` |
| `DeepMLP (128-64)` | `58.437` | `-0.138 ± 0.791` / `26.44°` | `0.552 ± 0.113` | `18.57 ± 3.40` | `13.95 ± 2.02` | `0.788 ± 0.041` |
| `TopographicCNN2D (GAP)` | `~7.0k` | **`-0.121 ± 0.848`** / `26.44°` | `0.480 ± 0.088` | `20.09 ± 3.02` | `15.23 ± 2.02` | `0.738 ± 0.044` |
| **`Ridge-Temporal`** *(lags 50/100ms, ema 0.25)* | **`5.765`** | `-0.983 ± 1.874` / `33.07°` | **`0.570 ± 0.187`** | **`18.23 ± 4.93`** | `13.72 ± 2.57` | **`0.810 ± 0.054`** |
| **`BioMLP-Temporal`** *(EDC/FDS + lags + ema)* | **`31.493`** | `-0.244 ± 1.191` / `26.60°` | **`0.564 ± 0.103`** | **`18.36 ± 3.40`** | **`13.71 ± 2.08`** | `0.791 ± 0.044` |

**Raciocínio Científico Consolidado (Fronteira de Pareto para o Artigo):**
1. **O Viés Temporal Causal melhorou consistentemente os dois paradigmas:**
   - `Ridge` $\rightarrow$ `Ridge-Temporal`: $R^2$ subiu de `0.560` para **`0.570`**, RMSE caiu de `18.44°` para **`18.23°`** e Pearson $r$ atingiu **`0.810`**.
   - `DeepMLP (58.4k)` $\rightarrow$ `BioMLP-Temporal (31.5k)`: mesmo cortando **46% dos parâmetros**, superou a `DeepMLP` em **todas as métricas personalizadas** ($R^2$: `0.552 -> 0.564`, RMSE: `18.57° -> 18.36°`, MAE: `13.95° -> 13.71°` — o **menor MAE global** — e reduziu o desvio padrão de `0.113` para **`0.103`**).
2. **Trade-off Real entre `Ridge-Temporal` e `BioMLP-Temporal`:**
   - **`Ridge-Temporal` (`5.765` params)** entrega a maior média pontual personalizada (`R² = 0.570`) com custo mínimo de hardware, mas **falha severamente em Zero-Shot (`R² = -0.983`, `RMSE = 33.07°`)** e sofre alta variância inter-sujeitos (`SD R² = 0.187`, colapsando no `Sub019` com `R² = -0.166` / `35.57°`).
   - **`BioMLP-Temporal` (`31.493` params)** combina a acurácia personalizada de ponta (`0.564`, `MAE = 13.71°`) com **quase metade do desvio padrão inter-sujeitos (`0.103` vs. `0.187`)**, **Zero-Shot `6.47°` mais preciso (`26.60°` vs. `33.07°`)** e robustez em casos difíceis (`Sub019` subiu de `-0.166` no `Ridge-Temporal` para **`+0.313`** no `BioMLP-Temporal`!).


#### Etapa 5 — Kernels Vitis HLS Prontos para Embarcar & C-Simulation Validada (Bit-Accurate)

Implementamos os dois kernels sintetizáveis da Fronteira de Pareto e o exportador completo [`scripts/export_hls_project.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/scripts/export_hls_project.py), validados localmente em **C++17 (`clang++ -Wall -Wextra`)** via [`hls/hls_fixed_types.hpp`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/hls/hls_fixed_types.hpp) (emulador *bit-accurate* de `ap_fixed<W, I, AP_RND, AP_SAT>` fora do Vitis HLS) sobre 20 passos sequenciais reais do `Sub001` (`rep2`), exercitando o *ring buffer* de 11 posições (`t, t-5, t-10`) e o `OutEMA (>> 2)`:

| Kernel HLS | Precisão / BRAM Estimada | Saturação | Erro Máx. C++ vs. Python (20 passos) | Status |
| :--- | :---: | :---: | :---: | :---: |
| [`biomlp_temporal.cpp`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/hls/biomlp_temporal.cpp) | `ap_fixed<18, 8>` / `31.157` params (`~68,5 KB`) | `0` | **`0.0371°`** | ✅ PASS |
| [`ridge_temporal.cpp`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/hls/ridge_temporal.cpp) | `ap_fixed<16, 8>` / `5.765` params (`~11,3 KB`) | `0` | **`0.0039°`** (`1 LSB`) | ✅ PASS |

**Descobertas e Decisões Críticas para Síntese em FPGA:**
1. **Faixa Dinâmica na Entrada Bruta (`hls_raw_t = ap_fixed<24, 12>`):** A inspeção dos dados brutos de `Sub001` mostrou que features `RMS/MAV/WL` atingem até `354.80` (com `STD_MEAN` até `72.94`). Por isso, a entrada `x_raw` e `STD_MEAN` utilizam `ap_fixed<24, 12>` (`[-2048, +2048)`), convertendo para `ap_fixed<18, 8>` (`BioMLP`) ou `ap_fixed<16, 8>` (`Ridge`) logo após a padronização Z-score dentro da FPGA.
2. **Sensibilidade de `1 LSB` no `Ridge` vs. Robustez do `BioMLP`:** Antes de alinhar o arredondamento intermediário de padronização em `ap_fixed<32, 16>` + *half-away-from-zero* (`std::round`), uma diferença de apenas `1 LSB` (`2^-8 = 0.003906`) em um canal padronizado multiplicou-se pelo peso máximo do `Ridge` (`69.81`), gerando `0.2695°` de desvio — confirmando empiricamente na C-Simulation por que manter pesos limitados no `BioMLP` traz maior estabilidade numérica em silício.
3. **Suíte de Testes Python:** Todos os `11` testes unitários em `emg_loso_regression/tests/` (`test_domain_contracts`, `test_signal_pipeline`, `test_connectors_and_metrics`) seguem passando após a conclusão da Etapa 5.


---

### 4.5 Otimização Biomédica com Custo Zero na FPGA: *Per-Subject Normalization* (UDA) & Curva de Calibração

Implementamos [`scripts/run_uda_and_calibration_study.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/scripts/run_uda_and_calibration_study.py) e avaliamos em piloto de 5 sujeitos (`Sub001`, `Sub002`, `Sub003`, mais os dois maiores outliers `Sub015` e `Sub019`) o impacto de recalibrar **apenas `STD_MEAN[384]` e `STD_INV_SCALE[384]`** com EMG não-rotulado do usuário (*Unsupervised Domain Adaptation — UDA*, **0 LUTs e 0 DSPs extras na FPGA**):

#### Resultado 1 — Salto em Zero-Shot Sem Nenhum Rótulo Vicon (`GlobalScaler` vs. `PS-Norm + UDA`)

| Modelo | Normalização | Zero-Shot $R^2$ | Zero-Shot RMSE (°) | Zero-Shot $r$ |
| :--- | :--- | :---: | :---: | :---: |
| `Ridge-Temporal` | `GlobalScaler` *(padrão)* | `-3.530 ± 6.217` | `47.16 ± 26.38°` | `0.440 ± 0.353` |
| `BioMLP-Temporal` | `GlobalScaler` *(padrão)* | `-1.108 ± 2.217` | `35.71 ± 16.30°` | `0.528 ± 0.395` |
| `Ridge-Temporal` | `PS-Norm + UDA` *(0 rótulos)* | `-0.303 ± 0.780` | `30.55 ± 6.47°` | `0.517 ± 0.208` |
| **`BioMLP-Temporal`** | **`PS-Norm + UDA` *(0 rótulos)*** | **`+0.205 ± 0.351`** | **`23.98 ± 3.57°`** | **`0.657 ± 0.240`** |

- **Destaques individuais (0 rótulos cinemáticos):** `Sub001` saltou de $R^2 = -0.139$ para **`+0.485`** ($r = 0.791$); `Sub002` de `-0.039` para **`+0.224`** ($r = 0.798$); `Sub019` de `+0.384` para **`+0.554`** ($r = 0.766$); e `Sub015` caiu de `64.13°` para `30.36°` de RMSE (e no `Ridge`, de `94.09°` para `41.69°`).

#### Resultado 2 — Curva de Eficiência de Calibração Supervisionada (`Head-TL` com `PS-Norm + UDA`)

| Modelo | Fração de Calibração | Pers. $R^2$ | Pers. RMSE (°) | Pers. $r$ |
| :--- | :---: | :---: | :---: | :---: |
| `Ridge-Temporal` (`PS-Norm`) | `100%` | `+0.436 ± 0.344` | `21.00 ± 8.47°` | `0.794 ± 0.098` |
| `BioMLP-Temporal` (`PS-Norm`) | `10%` *(~3,5s/tarefa)* | `+0.526 ± 0.181` | `19.03 ± 1.85°` | `0.796 ± 0.043` |
| **`BioMLP-Temporal` (`PS-Norm`)** | **`25%` *(~8,7s/tarefa)*** | **`+0.556 ± 0.164`** | **`18.45 ± 1.71°`** | **`0.806 ± 0.040`** |
| `BioMLP-Temporal` (`PS-Norm`) | `50%` *(só `rep0`)* | `+0.501 ± 0.204` | `19.35 ± 1.48°` | `0.795 ± 0.040` |
| `BioMLP-Temporal` (`PS-Norm`) | `100%` *(`rep0+rep1`)* | `+0.567 ± 0.158` | `18.21 ± 1.71°` | `0.812 ± 0.038` |

**Raciocínio Científico e Clínico:**
1. **Remoção de *Covariate Shift* Anatômico sem Hardware Extra:** Normalizar cada sujeito pela sua própria estatística EMG remove a variabilidade de ganho pele-eletrodo e coloca o espaço de entrada do `BioMLP` alinhado entre pessoas — transformando Zero-Shot médio negativo (`-1.108`) em **Zero-Shot positivo (`+0.205`, RMSE `-11.73°`, desvio `6×` menor)** apenas atualizando os vetores `STD_MEAN`/`STD_INV_SCALE` que já existem na FPGA.
2. **Por que `25%` (`rep0+rep1`) superou `50%` (`rep0` isolado):** Usar os primeiros `25%` de *ambas* as repetições (`rep0` e `rep1`) captura a pequena deriva temporal intra-sessão entre séries, atingindo praticamente o mesmo teto de `100%` (`0.556` vs. `0.567`) com **4× menos tempo de calibração** e superando o `Ridge-Temporal` completo (`0.436`) com apenas **10% dos dados** (`0.526`).


---

### 4.6 Escala Oficial `BioMLP-Temporal + UDA` (21 Sujeitos) & Análise Clínica Final

Escalamos a normalização não-supervisionada (`PS-Norm + UDA`, flag `--per-subject-norm` em [`scripts/run_temporal_loso.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/scripts/run_temporal_loso.py)) para todos os **21 sujeitos** (`results/biomlp_temporal_uda/`, `5537.0s`), e geramos o pacote completo de figuras e tabelas clínicas via [`scripts/plot_loso_results.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/scripts/plot_loso_results.py) e [`scripts/plot_clinical_analysis.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/scripts/plot_clinical_analysis.py):

#### Tabela Consolidada Global — 6 Modelos ($N = 21$ Sujeitos, 5 Dedos)

| Modelo | Zero-Shot $R^2$ | Zero-Shot RMSE (°) | Zero-Shot $r$ | Pers. $R^2$ | Pers. RMSE (°) | Pers. $r$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Ridge (Linear)` | `-0.889 ± 1.705` | `32.60 ± 11.24°` | `0.499 ± 0.186` | `0.560 ± 0.175` | `18.44 ± 4.81°` | `0.801 ± 0.055` |
| `DeepMLP (128-64)` | `-0.138 ± 0.791` | `26.44 ± 5.44°` | `0.603 ± 0.187` | `0.552 ± 0.113` | `18.57 ± 3.40°` | `0.788 ± 0.041` |
| `TopographicCNN2D (GAP)` | `-0.121 ± 0.848` | `26.44 ± 3.93°` | `0.599 ± 0.127` | `0.480 ± 0.088` | `20.09 ± 3.02°` | `0.738 ± 0.044` |
| `Ridge-Temporal` | `-0.983 ± 1.874` | `33.07 ± 12.13°` | `0.513 ± 0.185` | **`0.570 ± 0.187`** | **`18.23 ± 4.93°`** | **`0.810 ± 0.054`** |
| `BioMLP-Temporal` | `-0.244 ± 1.191` | `26.60 ± 6.01°` | `0.604 ± 0.193` | `0.564 ± 0.103` | `18.36 ± 3.40°` | `0.791 ± 0.044` |
| **`BioMLP-Temporal + UDA`** | **`+0.052 ± 0.765`** | **`24.54 ± 4.38°`** | **`0.630 ± 0.200`** | `0.561 ± 0.100` | **`18.30 ± 2.82°`** | `0.789 ± 0.055` |

**Marcos Alcançados para o Artigo:**
1. **Único Modelo com $R^2$ Zero-Shot Médio Positivo ($N=21$):** O **`BioMLP-Temporal + UDA`** é o único modelo da ablação a atingir $R^2$ médio positivo em Zero-Shot (**`+0.052 ± 0.765`**, com `16/21` sujeitos positivos e `Sub010 = +0.583`, `Sub019 = +0.491`, `Sub001 = +0.449`, usando **0 rótulos Vicon** e **0 LUTs/DSPs extras na FPGA**), além do menor erro (`24.54°` vs. `33.07°` no `Ridge-Temporal`) e maior correlação (`0.630`).
2. **Estabilidade Recorde na Personalização (`SD RMSE = 2.82°`):** No regime personalizado, entregou o **menor desvio padrão entre os 21 participantes** (`SD RMSE = 2.82°` e `SD R² = 0.100`, contra `4.93°` / `0.187` no `Ridge-Temporal`), elevando o outlier `Sub019` de `-0.166` (`35.57°`) no `Ridge-Temporal` e `+0.313` (`27.84°`) no `BioMLP-Temporal (Global)` para **`+0.634` (`19.81°`)**.
3. **Análise Clínica (`fig4`, `fig5` e `table_clinical_breakdown.md`):** No `Sub001` (`rep2`), `ap_fixed<18, 8>` preservou **100% da acurácia do `float32`** em todas as faixas (`All Tasks`: `R² = 0.6437` vs. `0.6429`; `0.50 Hz`: `0.6547`; `0.75 Hz`: `0.6311`, mantendo NRMSE idêntico em `13.69%`), alcançando **`R² = 0.7235` (`r = 0.8650`, `RMSE = 14.79°`)** nas tarefas funcionais de preensão combinada (`Tasks 6–8`, e `R² = 0.4325` já em UDA Zero-Shot!).

---

### 4.7 Validação Física em Silício na Zybo Z7-20 (Vivado 2024.2 & PYNQ 3.0.1)

Os dois kernels da Fronteira de Pareto (`BioMLP-Temporal` e `Ridge-Temporal`) foram sintetizados, implementados pós-*Place & Route* no **Vivado / Vitis HLS 2024.2** (Windows) e validados fisicamente em silício na placa **Digilent Zybo Z7-20** (`xc7z020clg400-1`, PYNQ 3.0.1 *Belfast* rodando Ubuntu 22.04 em ARM Cortex-A9).

#### Adaptações de Toolchain (Windows + Vivado 2024.2 → PYNQ 3.0.1)
1. **Fluxo HLS Unificado (`v++ -c --mode hls` + `.cfg`):** No Vitis HLS 2024.2 no Windows, o fluxo Tcl legado (`vitis_hls -f`) grava caminhos relativos inconsistentes para arquivos de design em `add_files`. Migramos para [`biomlp_temporal.cfg`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/hls/biomlp_temporal.cfg) e [`ridge_temporal.cfg`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/hls/ridge_temporal.cfg) via `v++ -c --mode hls` (que já empacota o IP `ip_catalog`).
2. **Alinhamento de Arredondamento `AP_RND_INF`:** Em [`hls_fixed_types.hpp`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/hls/hls_fixed_types.hpp), substituímos `AP_RND` (*half-up*) por `AP_RND_INF` (*half-away-from-zero*, equivalente ao `std::round` / `_q_half_away` do Python). Sem isso, o `BioMLP` já passava com `0.076°`, mas com `AP_RND_INF` atingiu **`0.033203°`** na C-Simulation (e no `Ridge`, `0.269531°`).
3. **Limite de 260 Caracteres no Windows (`subst W:`):** Os nomes internos de `ring_buf` gerados pelo Vitis HLS excederam 260 bytes no caminho completo do usuário durante a etapa de síntese do Block Design; o mapeamento temporário `subst W: <repo>` resolveu sem alterar o repositório.
4. **Block Design sem `board_files` (`FCLK_CLK0 = 50 MHz`):** Em [`build_vivado_overlay.tcl`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/scripts/build_vivado_overlay.tcl), instanciamos `processing_system7:5.5` (`PCW_CRYSTAL_PERIPHERAL_FREQMHZ = 33.333333`) ligado diretamente à porta `s_axi_CTRL` via `M_AXI_GP0` (já que o FSBL/Linux do PYNQ inicializa DDR e MIO no boot), exportando `.bit`, `.hwh`, `*_hw.h` e relatórios pós-implementação. O benchmark em placa roda via [`run_pynq_benchmark.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/scripts/run_pynq_benchmark.py).

---

#### Tabela Consolidada Global em Silício — Os 7 Critérios (`xc7z020clg400-1` @ 50 MHz)

*(Medições reais na Zybo Z7-20 sobre 20 passos sequenciais × 10 repetições = 200 inferências por modelo, após 1 passagem completa de warmup; área, timing e potência extraídos dos relatórios pós-implementação do Vivado 2024.2).*

| Critério / Métrica | `BioMLP-Temporal` (`ap_fixed<18,8>`) | `Ridge-Temporal` (`ap_fixed<16,8>`) | Leitura Comparativa |
| :--- | :---: | :---: | :--- |
| **1. Slice LUTs** *(de 53.200)* | **`1.762` (`3,31%`)** | `2.422` (`4,55%`) | `BioMLP` usa **27,3% menos LUTs** |
| **1. Flip-Flops (`Slice Registers`)** *(de 106.400)* | `1.495` (`1,41%`) | **`1.025` (`0,96%`)** | Ambos < 1,5% da Z7-20 |
| **2. Blocos DSP (`DSP48E1`)** *(de 220)* | `6` (`2,73%`) | **`3` (`1,36%`)** | Reúso extremo via `II = 1` |
| **2. Memórias BRAM (`36Kb Tiles`)** *(de 140)* | `22,5` (`16,07%`) | **`7,5` (`5,36%`)** | Recurso dominante (`31k` vs. `5,7k` pesos) |
| **3. Latência PL pura (`mean / p95 / max`)** | `628,77 / 619,73 / 1.675,53 µs` | **`216,91 / 217,10 / 1.120,81 µs`** | `Ridge` `2,90×` menor na PL; ambos < 0,65 ms |
| **3. Latência MMIO Write / Read (`mean`)** | `150,30 / 60,34 µs` | `148,35 / 67,65 µs` | Slice NumPy `mmio.array` (`~10,3 MB/s`) |
| **3. Latência E2E + MMIO (`mean / p95 / max`)** | `839,41 / 827,92 / 1.893,77 µs` | **`432,91 / 439,19 / 1.390,45 µs`** | Ganho de **9,1×** / **16,9×** vs. loop Python (`~7,5 ms`) |
| **4. Throughput PL pura (@ 50 MHz)** | `1.590 inf/s` | **`4.610 inf/s`** | **15,9×** e **46,1×** acima dos 100 Hz |
| **4. Throughput E2E real na Zybo** | `1.191 inf/s` | **`2.310 inf/s`** | **11,9×** e **23,1×** acima dos 100 Hz |
| **5. WNS / WHS pós-Route (@ 50 MHz)** | **`+9,762 ns` / `+0,039 ns`** | `+8,464 ns` / `+0,030 ns` | `0` violações (`4.901` e `2.960` endpoints) |
| **5. Frequência Máxima Física ($f_{\max}$)** | **`97,68 MHz`** | `86,69 MHz` | `BioMLP` fecha **+11 MHz acima** do `Ridge` |
| **6. Erro Silício vs. Golden (`Max / RMSE`)** | **`0,033203°` / `0,014872°`** | `0,269531°` / `0,068574°` | **Bit-exact** com C-Sim; `BioMLP` **4,6×** mais preciso |
| **6. Preditivo LOSO ($N=21$, Zero-Shot / Pers.)** | **`R² = +0,052` / `RMSE = 18,30 ± 2,82°`** *(UDA)* | `R² = -0,983` / `RMSE = 18,23 ± 4,93°` | `BioMLP` único Zero-Shot positivo e menor variância |
| **Potência Dinâmica PL isolada** *(sem PS7)* | **`30 mW`** *(Clk 4, Logic 5, Sig 7, BRAM 12, DSP 2)* | `38 mW` *(Clk 3, Logic 15, Sig 14, BRAM 5, DSP 1)* | `BioMLP` consome **21% menos na PL** |
| **Potência Total SoC (PS7 + PL + Static)** | `1,694 W` *(PS7 `1,525 W`, Static `0,139 W`)* | `1,701 W` *(PS7 `1,525 W`, Static `0,138 W`)* | Dominada pelo subsistema ARM Cortex-A9 |
| **Energia PL pura / inferência** | `18,9 µJ` | **`8,2 µJ`** | Compatível com prótese portátil a bateria |

---

#### Camada 1 — Fundamentação Pedagógica (Intuição e Explicação Didática)

1. **O chip realmente acertou a conta?**
   Sim — com fidelidade praticamente idêntica ao software. Os ângulos dos 5 dedos variam em dezenas de graus (ex.: `-32°` a `+25°` na sequência golden). Na placa física, o **`BioMLP-Temporal`** desviou no máximo **`0,033°`** (e **`0,015°`** na média) em relação ao Python — menos de um trigésimo de grau, imperceptível mecanicamente em qualquer prótese ou órtese. Já o **`Ridge-Temporal`** desviou até **`0,270°`** (`0,069°` RMSE), ainda pequeno na prática, porém ~4,6× menos preciso numericamente.

2. **É rápido o suficiente para tempo real (100 Hz)?**
   O sistema de HD-sEMG/Vicon entrega um quadro novo a cada **10 milissegundos (`10.000 µs`)**. Contando **tudo** — enviar os 384 atributos do processador ARM para a FPGA, calcular na lógica reconfigurável e ler os 5 ângulos de volta —, o **`BioMLP`** levou **`0,84 ms`** (`839 µs`) e o **`Ridge`** levou **`0,43 ms`** (`433 µs`). Isso deixa **mais de 91% da janela de 10 ms livre** para aquisição de sinal, extração de features ou controle de atuadores.

3. **A lição do "cozinheiro rápido vs. garçom lento" (Otimização de Interface PS–PL):**
   Na primeira medição na Zybo, a FPGA calculava em `0,64 ms`, mas o tempo total batia **`7,66 ms`**. O motivo não era o hardware: o script Python fazia um laço de 384 chamadas individuais `mmio.write()`, como um garçom levando 1 grão de arroz por viagem até a cozinha (~`18 µs` por viagem = `7 ms` só de transporte). Ao trocar o laço por uma cópia em bloco vetorizada (`mmio.array[...]`, em C via NumPy) — **sem recompilar o bitstream** —, o envio caiu de `7.000 µs` para **`150 µs`** (47× mais rápido), derrubando o tempo total do `BioMLP` para **`0,84 ms`** (**9,1×** de ganho) e o do `Ridge` para **`0,43 ms`** (**16,9×** de ganho).

4. **Por que a rede neural (`BioMLP`) gastou menos LUTs e menos energia na PL que o modelo linear (`Ridge`)?**
   Parece contraditório, já que o `BioMLP` tem ~5,4× mais parâmetros (`31.157` vs. `5.765`). A analogia é usar peças que **encaixam direto em ferramentas prontas** versus peças que obrigam a **improvisar com ferramentas genéricas**:
   - Na FPGA, existem blocos físicos dedicados para multiplicação rápida (**DSP48E1**), que aceitam entradas de até **18 bits** de largura.
   - O `BioMLP` foi projetado especificamente em **`ap_fixed<18, 8>`**, onde as ativações e pesos principais (até 18 bits) encaixam na porta B dos blocos **DSP48E1** (`25×18` bits), alocando **6 DSPs** dedicados e deixando a lógica genérica quase ociosa (`1.762 LUTs`, apenas `5 mW`).
   - O `Ridge` faz multiplicações de **`24×24` bits** (`ap_fixed<24,12>` / acumulador `48` bits) no seu loop principal, ultrapassando o limite de 18 bits em ambos os operandos. Como resultado, o Vivado usou apenas **3 DSPs** mas precisou implementar mais aritmética e roteamento em lógica genérica (`2.422 LUTs`, triplicando o gasto em `Slice Logic` de `5 mW` para `15 mW` e tornando o caminho mais lento).

5. **O que aperta se formos para uma FPGA menor (ex.: Zybo Z7-10)?**
   Como os dois circuitos processam uma operação por ciclo em fila (*pipeline*), quase não gastam "calculadoras" (`DSPs` < 8% mesmo na Z7-10). O que aperta primeiro em chips menores é a **"estante de memória" interna (BRAM)** para guardar os `31.157` pesos do `BioMLP` e o histórico temporal (`22,5` tiles = **37,5%** de toda a BRAM da Zynq-7010).

---

#### Camada 2 — Aprofundamento Técnico (Fundamentação para Artigo / Defesa)

1. **Equivalência *Bit-Exact* C-Simulation $\leftrightarrow$ Silício e Sensibilidade Numérica:**
   O erro máximo medido fisicamente na Zybo Z7-20 igualou exatamente o erro da C-Simulation em software (`0,033203°` no `BioMLP` e `0,269531°` no `Ridge`). Isso comprova ausência de violações de *timing* no silício, integridade do protocolo `s_axi_CTRL` (`ap_ctrl_hs`) e persistência coerente do *ring buffer* de 11 posições (`t`, `t-5`, `t-10`) e do acumulador `OutEMA (>> 2)` ao longo de 200 inferências consecutivas com reinicialização via `reset_state`. Numericamente, a discrepância de `4,6×` no RMSE (`0,014872°` vs. `0,068574°`) decorre do passo de quantização (`2^-10` em `ap_fixed<18,8>` vs. `2^-8` em `ap_fixed<16,8>`) e da amplificação linear direta no `Ridge` (onde 1 LSB na padronização Z-score multiplica pelo maior peso `69,81`, produzindo `0,2695°`).

2. **Microarquitetura DSP48E1 (`25×18`) e Inversão de LUTs, $f_{\max}$ e Potência Dinâmica:**
   Pós-*Place & Route* a `50 MHz` (`T_clk = 20 ns`), o `BioMLP` obteve `WNS = +9,762 ns` ($f_{\max} = \frac{1000}{20 - 9,762} = 97,68\text{ MHz}$) contra `WNS = +8,464 ns` ($f_{\max} = 86,69\text{ MHz}$) do `Ridge` — uma vantagem de **`+10,99 MHz`**. Os logs de síntese explicam essa inversão estrutural: nos laços principais das camadas EDC/FDS (`mul_16s_24s_40` e `mul_17s_24s_41`), o `BioMLP` mantém um dos operandos dentro dos 18 bits da porta B do `DSP48E1` (`25×18`), alocando `6` DSPs com apenas `1.762 LUTs` e `5 mW` em `Slice Logic`. Já o `Ridge` instancia `mul_24s_24s_48` no loop de inferência, onde ambos os operandos (`24` bits) excedem a largura de `18` bits, resultando em `3` DSPs e maior pressão de síntese em LUTs (`2.422 LUTs`, `+37,5%` sobre o `BioMLP`), além de elevar a potência de `Slice Logic` (`15 mW` vs. `5 mW`) e `Signals` (`14 mW` vs. `7 mW`). O único recurso em que o `BioMLP` é mais custoso é BRAM (`22,5` vs. `7,5` tiles, `+7 mW`), refletindo diretamente a razão `5,4×` no número de parâmetros (`31.157` vs. `5.765`).

3. **Lei de Amdahl no Acoplamento PS–PL e Determinismo de Sistema Operacional:**
   Na arquitetura inicial com laço Python (`mmio.write()` por amostra), o transporte AXI4-Lite dominava **91,6%–96,7%** da latência E2E (`~7,0 ms` de `7,30–7,66 ms`). A vetorização via `mmio.array` transferiu `384 × 4 B = 1.536 B` em `~150 µs` (`~10,3 MB/s` sustentados em AXI4-Lite sem DMA), devolvendo o protagonismo à computação na PL (`74,9%` do E2E no `BioMLP`: `628,77 µs` de `839,41 µs`). Observa-se ainda que `p95 < mean` no `BioMLP` (`827,92 µs` vs. `839,41 µs`, com pico `max = 1.893,77 µs`): o acelerador físico tem determinismo estrito em `~31.400` ciclos (`~628 µs` @ 50 MHz), enquanto picos isolados de `~1 ms` são artefatos de preempção do escalonador Linux não-RT no ARM Cortex-A9. Caso futuras arquiteturas (ex.: janelas longas ou CNNs) aumentem o volume de entrada, a migração de `s_axilite` para `AXI4-Stream` + `AXI-DMA` elimina completamente esse *polling* e a cópia via CPU.

4. **Balanço Energético SoC vs. PL:**
   Os relatórios de potência mostram `1,694 W` (`BioMLP`) e `1,701 W` (`Ridge`) no chip completo, mas **`1,525 W` (~90%)** vêm do subsistema de processamento ARM (`PS7`) rodando Ubuntu/PYNQ e apenas **`30 mW`** (`BioMLP`) e **`38 mW`** (`Ridge`) correspondem à potência dinâmica da lógica programável (`PL`). Isso resulta em uma energia de computação pura de **`18,9 µJ/inferência`** no `BioMLP` e **`8,2 µJ/inferência`** no `Ridge`, viabilizando operação contínua de longa duração em sistemas vestíveis/protéticos (especialmente se o estágio de controle migrar para *bare-metal* ou Cortex-R5 em SoCs UltraScale+).

5. **Critério 7 — Limitações de Implementação e Escalabilidade Multi-FPGA:**
   Projetando a utilização física pós-implementação medida na Zynq-7020 contra os tetos de silício das três plataformas alvo do projeto:

   | Plataforma FPGA | LUTs (Disp.) | FFs (Disp.) | DSPs (Disp.) | BRAM 36Kb (Disp.) | Ocupação `BioMLP` (`1.762 LUT / 1.495 FF / 6 DSP / 22,5 BRAM`) | Ocupação `Ridge` (`2.422 LUT / 1.025 FF / 3 DSP / 7,5 BRAM`) |
   | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
   | **Zybo Z7-10** (`xc7z010`) | `17.600` | `35.200` | `80` | `60` | `10,0%` / `4,2%` / `7,5%` / **`37,5%`** | `13,8%` / `2,9%` / `3,8%` / `12,5%` |
   | **Zybo Z7-20** (`xc7z020`, medido) | `53.200` | `106.400` | `220` | `140` | `3,3%` / `1,4%` / `2,7%` / `16,1%` | `4,6%` / `1,0%` / `1,4%` / `5,4%` |
   | **AMD ZCU104** (`xczu7ev`) | `230.400` | `460.800` | `1.728` | `312` | `0,8%` / `0,3%` / `0,3%` / `7,2%` | `1,1%` / `0,2%` / `0,2%` / `2,4%` |

   - **Gargalo em dispositivos de baixo custo (Zynq-7010):** Ambos os modelos cabem sem necessidade de corte arquitetural, mas a **BRAM (`37,5%`)** é o primeiro recurso a limitar expansão no `BioMLP`. Modelos com camadas ocultas maiores ou convoluções espaço-temporais exigiriam quantização `int8`, *pruning* estruturado ou *streaming* de pesos da DDR via `AXI-DMA`.
   - **Margem em dispositivos de alto desempenho (ZCU104):** A folga acima de `92%` em todos os recursos permite aplicar `#pragma HLS UNROLL` parcial nos laços internos (reduzindo a latência PL para `< 50 µs`), operar a `> 150 MHz` em `DSP48E2` (`27×18`) e mover o pré-processamento HD-sEMG (`RMS`, `MAV`, `WL` nos 128 canais a `2052,52 Hz`) integralmente para a PL.

---

## 5. Fase 4: Decisão Estratégica (Linha B — MLD-BFM) & Plano de Refatoração Arquitetural (Padrão QI Tech)

### 5.1 Decisão Oficial — Linha B (Features Biomédicas Extremas: MLD-BFM → FPGA)

Com a **Linha A** (features simples `RMS/MAV/WL` + decoder com viés anatômico `BioMLP-Temporal` vs. `Ridge-Temporal`) validada ponta a ponta no protocolo LOSO ($N=21$) e fisicamente em silício na **Zybo Z7-20**, fica definida a próxima linha experimental do projeto baseada no framework **MLD-BFM** (*Multichannel Linear Descriptors + Block Field Method*, Molinari & Elias, 2026):

- **Pergunta Científica de Co-Design:** Em sistemas embarcado-clínicos de HD-sEMG, vale mais investir orçamento computacional em **features físicas/espaciais sofisticadas** (`MLD-BFM`: $\Sigma$ *Effective Field Strength*, $\Phi$ *Field Strength Variation Rate* e $\Omega$ *Spatial Complexity* em blocos `2×2`, reduzindo a entrada de `384` para **`192` features**) acopladas a um decoder compacto, ou em **features simples no domínio do tempo** (`RMS/MAV/WL`) acopladas a uma rede neural com viés anatômico (`BioMLP-Temporal`)?
- **Pré-requisito de Engenharia:** Antes de implementar o extrator `MLD-BFM`, o repositório passará por uma refatoração incremental no padrão **Base-Service (QI Tech)**, dividida em escopos pequenos, isolados e verificáveis (sem reescritas *big-bang* e sem acoplar experimentos em scripts monolíticos).

---

### 5.2 Auditoria Arquitetural (Desvios Identificados em Relação ao Padrão QI Tech)

A revisão do pacote `emg_loso_regression/` apontou cinco desvios em relação à filosofia definida originalmente em [`ARCHITECTURE.md`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/docs/ARCHITECTURE.md):

1. **Scripts gordos e vazamento entre scripts (`scripts/`):** [`run_temporal_loso.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/scripts/run_temporal_loso.py) (`362` linhas), [`run_uda_and_calibration_study.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/scripts/run_uda_and_calibration_study.py) (`319` linhas) e [`export_hls_project.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/scripts/export_hls_project.py) (`236` linhas) importam diretamente `tensorflow` e `sklearn` e realizam *cross-imports* entre scripts (`from run_loso_benchmark import ...`, `from run_temporal_loso import ...`), burlando a camada `controllers/`.
2. **Extração de features acoplada a 384 canais (`domain/` + `repositories/`):** [`features.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/src/emg_loso/domain/signal/features.py) e [`cache_repository.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/src/emg_loso/repositories/cache_repository.py) assumem `x_flat (384,)` (`RMS/MAV/WL`) fixo, sem `FeatureSet` enum nem `FeatureExtractorPort` em [`ports.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/src/emg_loso/domain/ports.py).
3. **Acoplamento de responsabilidades em `hls_export_connector.py` (`467` linhas):** [`hls_export_connector.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/src/emg_loso/connectors/hls_export_connector.py) concentra aritmética pura de ponto fixo (`FixedPointSpec`, `quantize_ap_fixed` — que pertence ao domínio), *folding* de `BatchNormalization` do Keras (conector) e emissão de código C++ `.h` (geração de artefatos).
4. **Dispersão de artefatos de hardware (`hls/` vs. `scripts/`):** Arquivos de síntese HLS (`.cpp`, `.hpp`, `.cfg`, `.tcl`), construção de overlay Vivado ([`build_vivado_overlay.tcl`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/scripts/build_vivado_overlay.tcl)) e benchmark em placa ([`run_pynq_benchmark.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/scripts/run_pynq_benchmark.py)) estão distribuídos sem uma fronteira clara de ciclo de vida de hardware.
5. **Defasagem documental:** [`emg_loso_regression/docs/ARCHITECTURE.md`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/docs/ARCHITECTURE.md) e [`emg_loso_regression/README.md`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/README.md) ainda referenciam `hls4ml_connector.py` e `Vitis HLS 2022.1`, não refletindo a arquitetura real em produção (`v++ -c --mode hls` 2024.2 + Vivado 2024.2 + PYNQ 3.0.1).

---

### 5.3 Escopos Menores de Desenvolvimento (Padrão QI Tech — 1 Escopo por Ciclo)

| Escopo | Camadas Alvo | Objetivo Central | Critério de Pronto (DoD) |
| :--- | :--- | :--- | :--- |
| **Escopo 1 — Contratos de Domínio & Extração Plugável** | `domain/`, `repositories/` | Criar `FeatureSet` enum (`TD_CLASSIC_384`, `MLD_BFM_192`) e `FeatureExtractorPort`; mover `FixedPointSpec` e quantização `ap_fixed` para `domain/quantization.py`; parametrizar `CacheRepository` por `FeatureSet`. | Testes de contrato (`test_domain_contracts.py`) e cache passando sem alterar resultados da Linha A. |
| **Escopo 2 — Controllers Puros & CLIs Finas** | `controllers/`, `scripts/` | Mover orquestração temporal, estudo UDA, *checkpointing* e exportação HLS para `controllers/` (`TemporalLosoController`, `UdaStudyController`, `HlsExportController`); eliminar 100% dos *cross-imports* entre scripts e remover `tensorflow`/`sklearn` de `scripts/*.py`. | `scripts/*.py` atuando apenas como *entrypoints* CLI finos; suíte `pytest` verde. |
| **Escopo 3 — Separação de Conectores, Hardware & Docs** | `connectors/`, `hardware/`, `docs/` | Fatiar `hls_export_connector.py` (folding Keras vs. gerador de headers C++); unificar artefatos de silício sob `hardware/{hls,vivado,pynq}`; atualizar `ARCHITECTURE.md` e `README.md` para Vivado 2024.2 + PYNQ 3.0.1. | `parse_hls_reports` e C-Simulation passando; documentação sincronizada com a árvore real. |
| **Escopo 4 — Linha B: Extrator MLD-BFM & Benchmark LOSO ($N=21$)** | `domain/signal/`, `tests/`, `results/` | Implementar $\Sigma$, $\Phi$ e $\Omega$ em blocos `2×2` (`192` features) obedecendo `FeatureExtractorPort`; validar invariantes matemáticas em testes unitários e rodar LOSO ($N=21$) para `Ridge-Temporal` e `BioMLP-Temporal (+ UDA)`. | Tabela comparativa justa Linha A (`384`) vs. Linha B (`192`) nos 21 sujeitos (`R²`, `RMSE`, `r`). |
| **Escopo 5 — Co-Design & Silício da Linha B na Zybo Z7-20** | `hardware/`, `docs/` | Exportar kernels `192` features (`v++ -c --mode hls`), gerar overlays Vivado 2024.2, medir custo real do extrator `MLD-BFM` (ARM vs. PL) e consolidar a tabela mestra Linha A vs. Linha B nos 7 critérios (+ projeção Z7-10 / ZCU104). | Resultados em silício da Linha B medidos na Zybo Z7-20 e registrados no `development_log.md`. |

---

## 6. Resultados Finais da Linha B (`MLD_BFM_96`, Molinari & Elias, 2026) & Comparação Mestra Linha A vs. Linha B

> **Correção de Geometria BFM (Confirmada):** Sobre duas matrizes `8×8` (`EDC` + `FDS`), blocos espaciais `2×2` não-sobrepostos geram `16 + 16 = 32` blocos $\times 3$ descritores ($\Sigma, \Phi, \Omega$) = **`96` features** (`48` por músculo — compressão exata de **4×** frente à Linha A de `384` features). O placeholder inicial `MLD_BFM_192` foi formalmente substituído por `FeatureSet.MLD_BFM_96` em [`enums.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/src/emg_loso/domain/enums.py).

---

### 6.1 Benchmark LOSO ($N = 21$ Sujeitos): Linha A (`TD_CLASSIC_384`) vs. Linha B (`MLD_BFM_96`)

Executado em [`results/mld_bfm_temporal_uda/`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/results/mld_bfm_temporal_uda/) com exatamente os mesmos parâmetros causais da Linha A (`lags=(5, 10)`, `OutEMA=0.25`, `PS-Norm + UDA`):

| Modelo | Linha (Features) | Regime | RMSE (°) | NRMSE (%) | MAE (°) | **$R^2$** | **Pearson $r$** | Tempo Treino ($N=21$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Ridge-Temporal` | Linha A (`384`) | Zero-Shot | `33,07 ± 12,13` | `27,25 ± 9,79` | `25,88 ± 8,43` | `-0,983 ± 1,874` | `0,513 ± 0,185` | — |
| `Ridge-Temporal + UDA` | **Linha B (`96`)** | Zero-Shot | `26,06 ± 4,06` | `21,07 ± 4,88` | `20,68 ± 3,97` | `-0,015 ± 0,689` | `0,593 ± 0,163` | — |
| `BioMLP-Temporal + UDA` | Linha A (`384`) | Zero-Shot | `24,54 ± 4,38` | `20,08 ± 5,24` | `19,09 ± 3,94` | **`+0,052 ± 0,765`** | `0,630 ± 0,200` | — |
| **`BioMLP-Temporal + UDA`** | **Linha B (`96`)** | **Zero-Shot** | **`24,48 ± 4,10`** | **`20,16 ± 4,75`** | **`19,09 ± 3,70`** | `+0,045 ± 0,648` | **`0,647 ± 0,162`** | — |
| `Ridge-Temporal` | Linha A (`384`) | Personalizado | `18,23 ± 4,93` | `14,26 ± 2,91` | `13,72 ± 2,57` | `0,570 ± 0,187` | `0,810 ± 0,054` | — |
| **`Ridge-Temporal + UDA`** | **Linha B (`96`)** | **Personalizado** | **`17,18 ± 2,82`** | **`13,49 ± 1,43`** | **`13,11 ± 2,05`** | **`0,623 ± 0,079`** | **`0,822 ± 0,031`** | **`271,2 s`** |
| `BioMLP-Temporal + UDA` | Linha A (`384`) | Personalizado | `18,30 ± 2,82` | `14,53 ± 1,65` | `13,81 ± 1,99` | `0,561 ± 0,100` | `0,789 ± 0,055` | `5.537,0 s` |
| **`BioMLP-Temporal + UDA`** | **Linha B (`96`)** | **Personalizado** | **`17,74 ± 2,57`** | **`14,13 ± 1,58`** | **`13,40 ± 1,91`** | **`0,585 ± 0,090`** | **`0,798 ± 0,039`** | **`2.430,3 s`** |

**Análise Estatística Pareada (Wilcoxon, $N=21$) & Análise por Dedo (Personalizado):**
1. **`BioMLP-Temporal + UDA` (ganho generalizado e significativo):** Linha B venceu em **`16/21` sujeitos** ($\Delta R^2 = +0{,}024$, $p = 0{,}042$; $\Delta\text{RMSE} = -0{,}56°$, $p = 0{,}024$). Zero-Shot obteve empate técnico ($9/21$, $p = 0{,}288$ em $R^2$; $12/21$, $p = 0{,}759$ em RMSE) com 4× menos entradas.
2. **`Ridge-Temporal` (novo recorde global `R² = 0,623` com `1.445` parâmetros):** Linha B venceu em **`13/21` sujeitos em $R^2$ (`14/21` em RMSE)** ($p = 0{,}089$ / $p = 0{,}055$) e cortou o desvio-padrão inter-sujeito em **2,3×** (`±0,187` $\rightarrow$ `±0,079`) ao eliminar colapsos críticos como o `Sub019` (`R² = -0,166` na Linha A $\rightarrow$ **`+0,644`** na Linha B).
3. **Por Dedo (A $\rightarrow$ B no Personalizado):**
   * `thumb_z`: `Ridge` `0,329` $\rightarrow$ **`0,417` (`+0,088`, `-1,08°`)** | `BioMLP` `0,269` $\rightarrow$ **`0,293` (`+0,025`)** *(maior atenuação do Thumb Penalty)*;
   * `little_z`: `Ridge` `0,596` $\rightarrow$ **`0,683` (`+0,087`, `-1,85°`)** | `BioMLP` `0,623` $\rightarrow$ **`0,656` (`+0,033`)**;
   * `ring_z`: `Ridge` `0,667` $\rightarrow$ **`0,726` (`+0,060`, `-1,38°`)** | `BioMLP` `0,670` $\rightarrow$ **`0,711` (`+0,041`)**;
   * `middle_z`: `Ridge` `0,657` $\rightarrow$ **`0,693` (`+0,036`, `-0,99°`)** | `BioMLP` `0,662` $\rightarrow$ **`0,689` (`+0,027`)**;
   * `index_z` *(empate técnico)*: `Ridge` `0,599` $\rightarrow$ `0,597` (`-0,002`) | `BioMLP` `0,583` $\rightarrow$ `0,578` (`-0,005`).

---

### 6.2 Validação Física em Silício na Zybo Z7-20 (`xc7z020clg400-1`, PL @ 50 MHz, PYNQ 3.0.1)

Kernels C++ refatorados em módulo único [`hls_ops.hpp`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/hls/hls_ops.hpp) (`AP_RND_INF`), exportados com `--prefix mld_` (`Sub001` alvo), sintetizados via `v++ -c --mode hls` + Vivado 2024.2 e medidos fisicamente na **Zybo Z7-20** (20 passos × 10 repetições, `mmio.array`):

| Critério de Hardware (PL @ 50 MHz) | `BioMLP-Temporal` **(Linha A, `384`)** | `mld_biomlp_temporal` **(Linha B, `96`)** | `Ridge-Temporal` **(Linha A, `384`)** | `mld_ridge_temporal` **(Linha B, `96`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Formato Ponto Fixo (`AP_RND_INF`)** | `ap_fixed<18, 8>` | `ap_fixed<18, 8>` | `ap_fixed<16, 8>` | `ap_fixed<16, 8>` |
| **Parâmetros (KB em ROM BRAM)** | `~62,5 KB` | **`10.421` (`22,9 KB`)** | `~11,5 KB` | **`1.445` (`2,8 KB`)** |
| **Slice LUTs (`53.200`)** | `1.762` (`3,31%`) | **`1.735` (`3,26%`)** | `2.422` (`4,55%`) | **`1.367` (`2,57%`, `-43,6%`)** |
| **Flip-Flops (`106.400`)** | `1.495` (`1,41%`) | **`1.450` (`1,36%`)** | `1.025` (`0,96%`) | **`1.010` (`0,95%`)** |
| **Block RAM Tiles (`140`)** | `22,5` (`16,07%`) | **`14,0` (`10,00%`, `-37,8%`)** | `7,5` (`5,36%`) | **`6,5` (`4,64%`)** |
| **DSPs (`220`)** | `6` (`2,73%`) | `6` (`2,73%`) | `3` (`1,36%`) | `4` (`1,82%`) |
| **WNS (`20 ns`) / $f_{\max}$** | `+9,762 ns` / `97,68 MHz` | `+9,281 ns` / `93,29 MHz` | `+8,464 ns` / `86,69 MHz` | **`+10,581 ns` / `106,17 MHz`** |
| **Latência MMIO Write / Read** | `150,30` / `60,34 µs` | **`72,33` / `70,02 µs`** | `148,35` / `67,65 µs` | **`62,30` / `72,39 µs`** |
| **Latência PL Pura** | `628,77 µs` | **`262,97 µs` (`2,39×`)** | `216,91 µs` | **`64,30 µs` (`3,37×`)** |
| **Latência E2E + MMIO** | `839,41 µs` | **`405,32 µs` (`2,07×`)** | `432,91 µs` | **`198,99 µs` (`2,18×`)** |
| **Throughput (PL / E2E)** | `1.590` / `1.191 inf/s` | **`3.803` / `2.467 inf/s`** | `4.610` / `2.310 inf/s` | **`15.552` / `5.025 inf/s`** |
| **Potência Dinâmica PL / Total Chip** | `30 mW` / `1,694 W` | **`23 mW` / `1,687 W`** | `38 mW` / `~1,69 W` | **`18 mW` / `1,681 W`** |
| **Energia por Inferência (PL)** | `18,86 µJ/inf` | **`6,05 µJ/inf` (`3,1×`)** | `8,24 µJ/inf` | **`1,16 µJ/inf` (`7,1×`)** |
| **Erro Max / RMSE vs. Golden** | `0,033203°` / `0,014872°` | **`0,029297°` / `0,009746°`** | `0,269531°` / `0,068574°` | **`0,011719°` / `0,005182°`** |

* **Viabilidade em FPGA menor (`Zynq xc7z010` — `17.600 LUTs`, `60 BRAM`, `80 DSPs`):** A Linha B cabe com folga extrema em uma Z7-10: `mld_ridge_temporal` consome apenas **`7,8%` LUTs / `10,8%` BRAM / `5,0%` DSPs**, e `mld_biomlp_temporal` apenas **`9,9%` LUTs / `23,3%` BRAM / `7,5%` DSPs**.

---

### 6.3 Co-Design PS vs. PL Medido no ARM Cortex-A9 @ 667 MHz (`armv7l`, PYNQ 3.0.1) — Lei de Amdahl

Medido em modo *streaming* real (`1` janela `(1, 308, 128)`, `100` repetições após `10` de *warmup*):

| Arquitetura Ponta a Ponta (`Zybo Z7-20`) | $T_{\text{PS}}$ *(ARM Cortex-A9, Python/NumPy)* | $T_{\text{MMIO+PL}}$ *(FPGA @ 50 MHz)* | **$T_{\text{total}}$** | **Cumpre `10 ms` (`100 Hz`)?** | **Fração no PS** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Linha A — `Ridge-Temporal`** | `6,69 ms` (`p95=6,75 ms`) | `0,43 ms` | **`7,13 ms`** | **SIM** (`140 Hz`) | `93,9%` |
| **Linha A — `BioMLP-Temporal`** | `6,69 ms` (`p95=6,75 ms`) | `0,84 ms` | **`7,53 ms`** | **SIM** (`133 Hz`) | `88,9%` |
| **Linha B — `MLD Ridge-Temporal`** | `17,00 ms` (`p95=17,08 ms`) | **`0,20 ms`** | **`17,20 ms`** | **NÃO em Python/PS** (`58 Hz`) | **`98,8%`** |
| **Linha B — `MLD BioMLP-Temporal`** | `17,00 ms` (`p95=17,08 ms`) | **`0,41 ms`** | **`17,41 ms`** | **NÃO em Python/PS** (`57 Hz`) | **`97,7%`** |

*(Observação adicional de engenharia de software: na Linha B, a fusão de passe + BLAS `matmul` + identidade $\operatorname{tr}(\mathbf{C}) = K\Sigma^2$ já reduziu a latência da extração no host Apple Silicon `arm64` de `1.045,3 µs` para **`350,6 µs`** — speedup de `2,98×`; no ARM `armv7l` sem aceleração dedicada em C/PL, os `32` `eigvalsh(4x4)` custam `17,00 ms`.)*

**Conclusão Definitiva de Co-Design:**
1. Se a extração permanecer em **software no PS (`Python/NumPy`)**, a **Linha A (`TD_CLASSIC_384`)** vence no critério de tempo real estrito (`7,1–7,5 ms < 10 ms`), pois a economia de `0,23–0,43 ms` na PL da Linha B não compensa os `+10,31 ms` de covariância/autovalores no ARM.
2. Por outro lado, como a **Linha B (`MLD_BFM_96`)** entrega a **melhor acurácia LOSO (`R² = 0,623`)**, menor variância inter-sujeito, inferência na PL de apenas **`64,3 µs` (`18 mW`)** e deixa **`>96%` da FPGA livre** (`2,57%` de LUTs), ela estabelece o próximo passo natural óbvio: **migrar a extração `MLD-BFM` (`32 × 4×4` covariâncias) para C/NEON no ARM ou IP dedicado na própria PL**, unindo `R² = 0,623` com `< 1 ms` ponta a ponta.

---

### 6.4 Fechamento do Co-Design: Acelerador *End-to-End* 100% na PL (`mld_e2e_ridge`, `S_AXI_HP0`)

Implementamos e validamos em silício o acelerador unificado **[`mld_e2e_ridge.cpp`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/hls/mld_e2e_ridge.cpp)** + **[`mld_bfm_extract.cpp`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/hls/mld_bfm_extract.cpp)** conectando o PS diretamente à PL via barramento de alta velocidade **`m_axi GMEM` $\leftrightarrow$ `/ps7/S_AXI_HP0`** (`DDR @ 0x0000_0000`, `512 MB`):

* **Fluxo 100% em Hardware (`PL @ 50 MHz`):** PS grava a janela bruta `(308, 128)` em buffer contíguo DMA (`pynq.allocate` + `flush`), a PL faz leitura *burst* única da DDR, acumula em passe único (`~2,4 KB` de RAM interna) as 32 covariâncias `4×4`, calcula os autovalores via **Jacobi Cíclico `4×4`** (4 varreduras fixas = 24 rotações Givens determinísticas), gera `[Sigma | Phi | Omega]` (96 features) e alimenta internamente o regressor **`mld_ridge_temporal`** (`288 -> 5` + `OutEMA >> 2`), devolvendo os `5` ângulos via AXI-Lite (`tb_mld_e2e_ridge.cpp`: **`0.0 deg diff`** bit-exact vs. pipeline separado).

#### Recursos & Timing Vivado 2024.2 (`xc7z020clg400-1`, PL @ 50 MHz)
* **Utilização:** **`12.460 LUTs`** (`23,42%` de `53.200`), **`12.415 FFs`** (`11,67%` de `106.400`), **`28 BRAM Tiles`** (`20,00%` de `140`), **`117 DSP48E1`** (`53,18%` de `220`).
* **Temporização:** **`WNS = +6,617 ns`** ($f_{\max} = \mathbf{74,72\text{ MHz}}$, `0` endpoints violados).
* **Potência:** **`1,840 W`** total no chip (`1,697 W` dinâmico, `0,144 W` estático), sendo **`169 mW` dinâmicos na PL** (`1,12 mJ` por janela E2E).
* **Fronteira Multi-FPGA (7º Critério):** Por consumir **`117 DSP48E1`** devido aos operadores `float` de `Jacobi 4×4` + `log/exp/sqrt`, o acelerador *end-to-end* **excede** o orçamento da `xc7z010` (`80 DSPs`) e **exige** a `xc7z020` (`220 DSPs`), fechando quantitativamente a fronteira de escalabilidade entre os dois dispositivos.

#### Medição Real na Zybo Z7-20 ([`run_pynq_e2e_benchmark.py`](file:///Users/joaogabriel/Documents/workingOn/emg_loso_regression/scripts/run_pynq_e2e_benchmark.py), 50 iterações após 5 warmup)

| Etapa do Pipeline E2E (`EMG 308×128 -> 5 DoFs`) | Média (µs) | p95 (µs) | Máximo (µs) |
| :--- | :---: | :---: | :---: |
| **DMA Copy + Cache Flush (`PS -> DDR`)** | `425,12` | `473,03` | `532,77` |
| **PL End-to-End (`MLD-BFM 96 + Jacobi 4×4 + Ridge`)** | **`6.609,01`** (`6,61 ms`) | `6.616,22` | `6.670,55` |
| **MMIO Read (`5` ângulos `ap_fixed<16, 8>`)** | `163,87` | `175,55` | `219,08` |
| **TOTAL Ponta a Ponta (`T_total`)** | **`7.198,00` (`7,198 ms`)** | **`7.257,63` (`7,26 ms`)** | **`7.363,44` (`7,36 ms`)** |

* **Throughput Real Ponta a Ponta:** **`138,9 Hz`** (`151,3 Hz` na PL pura).
* **Conclusão Final (A Lei de Amdahl Resolvida):** Migrar a extração `MLD-BFM` do Python/PS para a FPGA via `S_AXI_HP0` derrubou $T_{\text{total}}$ da Linha B de **`17,20 ms` (`58 Hz`) para `7,198 ms` (`138,9 Hz` — speedup de `2,39×`)**, cumprindo com **`2,80 ms` de folga** a restrição *hard real-time* de **`10 ms` (`100 Hz`)** enquanto entrega o recorde preditivo LOSO do projeto (**`R² = 0,623 ± 0,079`**, `RMSE = 17,18°`).
