# HD-sEMG Continuous Multi-DoF Kinematics Regression & FPGA Co-Design

Plataforma de pesquisa, benchmark científico e co-design hardware–software para **decodificação cinemática contínua dos 5 dedos da mão** (`thumb_z`, `index_z`, `middle_z`, `ring_z`, `little_z`) a partir de sinais de **Eletromiografia de Superfície de Alta Densidade (HD-sEMG, 128 canais em duas matrizes $8 \times 8$ sobre os músculos EDC e FDS)**, visando embarque em tempo real em **FPGAs Xilinx/AMD** (**Zynq-7010**, **Zynq-7020** e **ZCU104**).

> **Escopo Vivo de Pesquisa:** Enquanto a classificação discreta de gestos encontra-se próxima da saturação, este repositório concentra-se no desafio aberto da **regressão contínua Multi-DoF** sob o protocolo **Leave-One-Subject-Out (LOSO, $N = 21$ sujeitos)**, explorando sistematicamente **viés indutivo biomédico**, **adaptação rápida ao usuário** e **fronteiras de Pareto em silício**.

---

## 1. Pilares Científicos e Frentes de Investigação

O repositório foi projetado como uma linha de produção experimental (*apples-to-apples*) capaz de avaliar múltiplas representações fisiológicas e arquiteturas sob o mesmo rigor metodológico:

1. **Condicionamento Causal & Representações Biomédicas do Sinal:**
   - Filtragem passa-alta Butterworth causal ($20\text{ Hz}$, SOS Biquad) espelhando hardware em *streaming* a $2052{,}52\text{ Hz}$, com janelamento deslizante de $150\text{ ms}$ sincronizado à cinemática Vicon ($100\text{ Hz}$).
   - Exploração comparativa de representações fisiológicas:
     - **Domínio do Tempo (TD):** `RMS`, `MAV` e `WL` normalizado (*hardware-aware*).
     - **Dinâmica Temporal Causal:** atraso eletromecânico (**EMD**, janelas passadas de $50\text{–}100\text{ ms}$ sem vazamento entre gravações) e inércia mecânica articular (`OutEMA`).
     - **Descritores Espaciais de Campo (MLD-BFM):** modelagem em blocos $2\times 2$ (*Effective Field Strength* $\Sigma$, *Variation Rate* $\Phi$ e *Spatial Complexity* $\Omega$).
     - **Topologia Muscular Anatômica:** preservação da identidade espacial dos arrays $8\times 8$ e separação Agonista–Antagonista (**FDS** flexor vs. **EDC** extensor).

2. **Validação Cross-Subject & Personalização Eficiente ($N = 21$):**
   - Protocolo **LOSO** estrito (20 sujeitos no treino base, 1 sujeito inédito isolado para teste) com guarda programática contra *data leakage*.
   - Avaliação em três regimes progressivos:
     - **Zero-Shot:** inferência direta no usuário inédito.
     - **UDA (*Unsupervised Domain Adaptation*):** recalibração apenas das estatísticas de normalização EMG (custo zero de hardware e zero rótulos cinemáticos).
     - **Personalização (*Head-TL*):** adaptação rápida apenas da cabeça de regressão linear (mantendo o *backbone* congelado e reutilizável na FPGA).

3. **Co-Design Algoritmo–Silício & Síntese Multi-FPGA:**
   - Folding matemático de `BatchNormalization` e simulação *bit-accurate* em ponto fixo (`ap_fixed<W, I>`) no PC antes da síntese RTL.
   - Kernels C++ modulares escritos para **Vitis HLS** (e comparação contra fluxos automáticos), acompanhados de suíte de testes unitários, testbenches C++17 e scripts automatizados de síntese/extração de métricas para **Zynq-7010**, **Zynq-7020** e **ZCU104** (LUTs, FFs, DSPs, BRAM, latência, throughput e $f_{\max}$).

```mermaid
flowchart LR
    subgraph ACQ["1. Aquisicao HD-sEMG (2052.52 Hz)"]
        A1["Matriz EDC 8x8 (Extensores)"]
        A2["Matriz FDS 8x8 (Flexores)"]
    end

    subgraph DSP["2. Pipes & Filters (Causal Hardware-Aware)"]
        F1["Filtro Passa-Alta 20 Hz (SOS Biquad)"]
        F2["Janela Deslizante 150 ms @ 100 Hz"]
        F3["Features (TD / MLD-BFM / Lags EMD)"]
    end

    subgraph EVAL["3. Microkernel LOSO (N = 21)"]
        M1["Adaptacao Sem Rotulos (UDA Z-Score)"]
        M2["Zero-Shot & Head-TL (5 Dedos)"]
    end

    subgraph FPGA["4. Co-Design & Sintese Vitis HLS"]
        H1["BN Folding & Quantizacao (ap_fixed)"]
        H2["Zynq-7010 / Zynq-7020 / ZCU104"]
    end

    A1 --> F1
    A2 --> F1
    F1 --> F2 --> F3
    F3 --> M1 --> M2
    M2 --> H1 --> H2
```

---

## 2. Estrutura do Repositório

```text
workingOn/
├── README.md                          # Visão geral do projeto de pesquisa e guia do repositório
├── docs/                              # Fundamentação científica, notas de hardware e diário de decisões
│   ├── development_log.md             # Diário completo de evolução, ablações e tomada de decisão para o artigo
│   ├── emgMachineLearningLiteratureReview.md
│   ├── embeddedAIStudyNotes.md
│   └── MLandDLFromScratch.md
├── emg_loso_regression/               # [Pacote Principal — Fonte de Verdade]
│   ├── docs/ARCHITECTURE.md           # [RFC-0001] Especificação Base-Service + Pipes & Filters + Microkernel
│   ├── src/emg_loso/
│   │   ├── domain/                    # Entidades imutáveis, contratos (Protocols), anti-leakage e DSP puro (signal/)
│   │   ├── repositories/              # Leitura de CSVs brutos e cache binário idempotente em .npz
│   │   ├── connectors/                # Plugins de modelos (Ridge, MLP, BioMLP, CNN2D) e exportador HLS
│   │   └── controllers/               # Núcleo LOSO e métricas vetorizadas Multi-DoF (RMSE, NRMSE, MAE, R², r)
│   ├── hls/                           # Kernels C++ Vitis HLS, testbenches e matriz TCL multi-FPGA
│   ├── scripts/                       # Runners LOSO, estudos UDA/calibração, plotters e exportador HLS
│   ├── tests/                         # Suíte de testes unitários automatizados
│   └── results/                       # Tabelas e métricas auditáveis geradas pelos experimentos
├── emg_hls4ml_mvp/                    # [Fase 1 — MVP] Prova de conceito inicial em 1 sujeito / 1 DoF e notebooks
└── hls4ml_tutorial/                   # Tutoriais e experimentos de referência com hls4ml
```

---

## 3. Arquitetura de Software do Pacote Principal (`emg_loso_regression/`)

O núcleo de código em [`emg_loso_regression/`](emg_loso_regression/README.md) segue a arquitetura descrita na **[RFC-0001](emg_loso_regression/docs/ARCHITECTURE.md)**, combinando três padrões para permitir experimentação rápida sem perder rigor científico ou portabilidade para hardware:

- **Base-Service (`domain/`, `repositories/`, `connectors/`, `controllers/`):** isola regras científicas e matemáticas de detalhes de I/O, frameworks de Deep Learning (`Keras`/`scikit-learn`) e ferramentas de síntese.
- ***Pipes & Filters* (`domain/signal/`):** estágios matemáticos sem estado e testáveis isoladamente (filtragem, janelamento causal, extração de features, topografia $8\times 8$ e contexto temporal), espelhando o fluxo de dados em FPGA.
- ***Microkernel* (`controllers/` + `connectors/`):** o `LosoController` aplica exatamente a mesma divisão de dados, padronização sem vazamento e cálculo Multi-DoF a qualquer modelo que implemente `AdaptableRegressorPort`, gerando comparativos consistentes e exportáveis.

```mermaid
flowchart TB
    CLI["scripts/ (Runners LOSO, UDA, Plotters, Exportador HLS)"]
    CTRL["controllers/ (LosoController, FeatureStandardizer, Metrics 5-DoF)"]
    REPO["repositories/ (CSV Discovery, Cache .npz Atomico)"]
    DOM["domain/ (Entities, FoldPartition Anti-Leakage, Ports, DSP signal/)"]
    CONN["connectors/ (Ridge, DeepMLP, BioMLP, CNN2D, HLS ap_fixed Exporter)"]
    HLS["hls/ (Kernels C++ Vitis HLS, Testbenches, run_synth_matrix.tcl)"]

    CLI --> CTRL
    CLI --> CONN
    CLI --> REPO
    CTRL --> DOM
    CTRL --> REPO
    CTRL --> CONN
    REPO --> DOM
    CONN --> DOM
    CONN --> HLS
```

---

## 4. Fluxo Rápido de Execução

A partir de `emg_loso_regression/` (usando o ambiente Python com TensorFlow/SciPy/NumPy configurado):

```bash
cd emg_loso_regression

# 1. Validar contratos, pipeline DSP, quantização e parser HLS
PYTHONPATH=src python -m unittest discover -s tests -v

# 2. Executar experimentos LOSO (com checkpoint por sujeito e isolamento de RAM)
PYTHONPATH=src python scripts/run_loso_benchmark.py --models ridge mlp cnn2d
PYTHONPATH=src:scripts python scripts/run_temporal_loso.py --models ridge_temporal biomlp_temporal --per-subject-norm

# 3. Gerar tabelas (CSV/MD) e figuras (PNG/PDF 300 DPI)
PYTHONPATH=src python scripts/plot_loso_results.py
PYTHONPATH=src python scripts/plot_clinical_analysis.py

# 4. Exportar pesos e validar C-Simulation local (C++17)
PYTHONPATH=src python scripts/export_hls_project.py
clang++ -std=c++17 -O2 -Wall -Wextra -Wno-unknown-pragmas -I hls hls/biomlp_temporal.cpp hls/tb_biomlp_temporal.cpp -o /tmp/tb_biomlp && /tmp/tb_biomlp

# 5. Síntese multi-FPGA no servidor Linux (Zynq-7010, Zynq-7020, ZCU104)
vitis_hls -f hls/run_synth_matrix.tcl
python scripts/parse_hls_reports.py --build-dir hls/hls_build --out-dir results/hls
```

---

## 5. Documentação Relacionada

- **Especificação Arquitetural:** [`emg_loso_regression/docs/ARCHITECTURE.md`](emg_loso_regression/docs/ARCHITECTURE.md)
- **Guia do Pacote Principal & Resultados Atuais:** [`emg_loso_regression/README.md`](emg_loso_regression/README.md)
- **Diário Científico e Decisões de Projeto:** [`docs/development_log.md`](docs/development_log.md)
- **Revisão Bibliográfica e Estratégia FPGA:** [`docs/emgMachineLearningLiteratureReview.md`](docs/emgMachineLearningLiteratureReview.md)
