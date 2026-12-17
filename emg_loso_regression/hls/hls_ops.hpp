#ifndef HLS_OPS_HPP
#define HLS_OPS_HPP

/**
 * @file hls_ops.hpp
 * @brief Primitivas modulares sintetizáveis (C++17 / Vitis HLS 2024.2) compartilhadas
 *        pelos kernels temporais das Linhas A (TD_CLASSIC_384) e B (MLD_BFM_96).
 *
 * Responsabilidades centralizadas (Single Source of Truth em hardware):
 * 1. Padronização Z-score em ponto fixo (`AP_RND_INF`) e preenchimento do ring buffer em BRAM;
 * 2. Cálculo dos índices causais de lag (`t`, `t-5`, `t-10`) no buffer circular;
 * 3. Particionamento anatômico Dual-Stream (`EDC` vs. `FDS`) agnóstico ao número de unidades;
 * 4. Blocos MAC com pipeline `II=1` para ramos paralelos, camada densa `BN-folded + ReLU`,
 *    regressão linear com lags e filtro causal `OutEMA` (`alpha = 0.25` via `delta >> 2`).
 */

#include "hls_fixed_types.hpp"

namespace hls_ops {

/**
 * @brief Aplica ativação ReLU e converte o acumulador de alta precisão para `data_t`.
 */
template <typename data_t>
inline data_t relu_cast(hls_acc_t val) {
#pragma HLS INLINE
    return (val > hls_acc_t(0)) ? data_t(val) : data_t(0);
}

/**
 * @brief Atualiza o filtro causal exponencial `OutEMA` (`alpha = 0.25`) sem gastar DSPs.
 *
 * Na primeira amostra (`reset_state=true`), inicializa o estado em `y_raw`.
 * Nas seguintes, aplica `y_t = y_{t-1} + ((y_raw - y_{t-1}) >> 2)`.
 */
template <typename data_t>
inline void update_ema_shift2(data_t y_raw, bool reset_state, data_t& ema_slot) {
#pragma HLS INLINE
    if (reset_state) {
        ema_slot = y_raw;
    } else {
        data_t delta = y_raw - ema_slot;
        ema_slot = ema_slot + (delta >> 2);
    }
}

/**
 * @brief Padroniza o vetor de entrada (`x_raw`) em Z-score e grava no ring buffer circular.
 *
 * Quando `reset_state=true`, replica a amostra padronizada em todos os slots de `ring_buf`
 * para inicializar o contexto causal sem transitórios de zero.
 */
template <int N_FLAT, int RING_LEN, typename data_t>
inline void standardize_and_push_ring(
    const hls_raw_t x_raw[N_FLAT],
    const hls_raw_t mean[N_FLAT],
    const data_t inv_scale[N_FLAT],
    bool reset_state,
    int write_ptr,
    data_t ring_buf[RING_LEN][N_FLAT]
) {
#pragma HLS INLINE
    for (int i = 0; i < N_FLAT; ++i) {
#pragma HLS PIPELINE II=1
        hls_acc_t diff = hls_acc_t(x_raw[i]) - hls_acc_t(mean[i]);
        data_t normed = data_t(diff * hls_acc_t(inv_scale[i]));
        if (reset_state) {
            for (int s = 0; s < RING_LEN; ++s) {
                ring_buf[s][i] = normed;
            }
        } else {
            ring_buf[write_ptr][i] = normed;
        }
    }
}

/**
 * @brief Resolve os 3 slots temporais causais `{t, t-5, t-10}` no buffer circular.
 */
template <int RING_LEN>
inline void compute_lag_slots(int write_ptr, int lag_slots[3]) {
#pragma HLS INLINE
    lag_slots[0] = write_ptr;
    lag_slots[1] = (write_ptr + RING_LEN - 5) % RING_LEN;
    lag_slots[2] = (write_ptr + RING_LEN - 10) % RING_LEN;
}

/**
 * @brief Separa o contexto temporal nos dois ramos anatômicos `EDC` (extensor) e `FDS` (flexor).
 *
 * Suporta tanto `TD_CLASSIC_384` (`UNITS_PER_MUSCLE=64` eletrodos) quanto
 * `MLD_BFM_96` (`UNITS_PER_MUSCLE=16` blocos 2x2), varrendo os 3 descritores.
 */
template <int N_FLAT, int N_MUSCLE_FEAT, int UNITS_PER_MUSCLE, int N_LAGS, int RING_LEN, typename data_t>
inline void partition_dual_stream(
    const data_t ring_buf[RING_LEN][N_FLAT],
    const int lag_slots[N_LAGS],
    data_t x_edc[N_MUSCLE_FEAT * N_LAGS],
    data_t x_fds[N_MUSCLE_FEAT * N_LAGS]
) {
#pragma HLS INLINE
    for (int k = 0; k < N_LAGS; ++k) {
        const int slot = lag_slots[k];
        for (int feat = 0; feat < 3; ++feat) {
            for (int u = 0; u < UNITS_PER_MUSCLE; ++u) {
#pragma HLS PIPELINE II=1
                const int out_idx = k * N_MUSCLE_FEAT + feat * UNITS_PER_MUSCLE + u;
                const int src_base = feat * (2 * UNITS_PER_MUSCLE);
                x_edc[out_idx] = ring_buf[slot][src_base + u];
                x_fds[out_idx] = ring_buf[slot][src_base + UNITS_PER_MUSCLE + u];
            }
        }
    }
}

/**
 * @brief Executa os dois codificadores densos paralelos (`EDC` e `FDS`) com `BN-folded + ReLU`
 *        e concatena diretamente em `merged[0 .. 2*BRANCH_UNITS-1]`.
 */
template <int BRANCH_IN, int BRANCH_UNITS, typename data_t>
inline void dual_stream_branch_relu(
    const data_t x_edc[BRANCH_IN],
    const data_t x_fds[BRANCH_IN],
    const data_t w_edc[BRANCH_IN][BRANCH_UNITS],
    const data_t b_edc[BRANCH_UNITS],
    const data_t w_fds[BRANCH_IN][BRANCH_UNITS],
    const data_t b_fds[BRANCH_UNITS],
    data_t merged[BRANCH_UNITS * 2]
) {
#pragma HLS INLINE
    for (int j = 0; j < BRANCH_UNITS; ++j) {
        hls_acc_t acc_e = hls_acc_t(b_edc[j]);
        hls_acc_t acc_f = hls_acc_t(b_fds[j]);
        for (int i = 0; i < BRANCH_IN; ++i) {
#pragma HLS PIPELINE II=1
            acc_e += hls_acc_t(x_edc[i]) * hls_acc_t(w_edc[i][j]);
            acc_f += hls_acc_t(x_fds[i]) * hls_acc_t(w_fds[i][j]);
        }
        merged[j] = relu_cast<data_t>(acc_e);
        merged[BRANCH_UNITS + j] = relu_cast<data_t>(acc_f);
    }
}

/**
 * @brief Camada densa `IN_DIM -> OUT_DIM` com BatchNorm já fundido e ativação `ReLU`.
 */
template <int IN_DIM, int OUT_DIM, typename data_t>
inline void dense_relu_layer(
    const data_t x_in[IN_DIM],
    const data_t w[IN_DIM][OUT_DIM],
    const data_t b[OUT_DIM],
    data_t y_out[OUT_DIM]
) {
#pragma HLS INLINE
    for (int j = 0; j < OUT_DIM; ++j) {
        hls_acc_t acc = hls_acc_t(b[j]);
        for (int i = 0; i < IN_DIM; ++i) {
#pragma HLS PIPELINE II=1
            acc += hls_acc_t(x_in[i]) * hls_acc_t(w[i][j]);
        }
        y_out[j] = relu_cast<data_t>(acc);
    }
}

/**
 * @brief Cabeça linear final (`IN_DIM -> N_DOFS`) acoplada ao filtro `OutEMA (>> 2)`.
 */
template <int IN_DIM, int N_DOFS, typename data_t>
inline void dense_linear_ema_layer(
    const data_t x_in[IN_DIM],
    const data_t w[IN_DIM][N_DOFS],
    const data_t b[N_DOFS],
    bool reset_state,
    data_t ema_state[N_DOFS],
    data_t y_out[N_DOFS]
) {
#pragma HLS INLINE
    for (int d = 0; d < N_DOFS; ++d) {
        hls_acc_t acc = hls_acc_t(b[d]);
        for (int j = 0; j < IN_DIM; ++j) {
#pragma HLS PIPELINE II=1
            acc += hls_acc_t(x_in[j]) * hls_acc_t(w[j][d]);
        }
        data_t y_raw = data_t(acc);
        update_ema_shift2(y_raw, reset_state, ema_state[d]);
        y_out[d] = ema_state[d];
    }
}

/**
 * @brief Regressão linear Ridge sobre `N_LAGS` slots do ring buffer acoplada ao `OutEMA (>> 2)`.
 */
template <int N_FLAT, int N_LAGS, int RING_LEN, int N_DOFS, typename data_t>
inline void ridge_lagged_ema_layer(
    const data_t ring_buf[RING_LEN][N_FLAT],
    const int lag_slots[N_LAGS],
    const data_t w[N_FLAT * N_LAGS][N_DOFS],
    const data_t b[N_DOFS],
    bool reset_state,
    data_t ema_state[N_DOFS],
    data_t y_out[N_DOFS]
) {
#pragma HLS INLINE
    for (int d = 0; d < N_DOFS; ++d) {
        hls_acc_t acc = hls_acc_t(b[d]);
        for (int k = 0; k < N_LAGS; ++k) {
            const int slot = lag_slots[k];
            const int w_base = k * N_FLAT;
            for (int i = 0; i < N_FLAT; ++i) {
#pragma HLS PIPELINE II=1
                acc += hls_acc_t(ring_buf[slot][i]) * hls_acc_t(w[w_base + i][d]);
            }
        }
        data_t y_raw = data_t(acc);
        update_ema_shift2(y_raw, reset_state, ema_state[d]);
        y_out[d] = ema_state[d];
    }
}

} // namespace hls_ops

#endif // HLS_OPS_HPP
