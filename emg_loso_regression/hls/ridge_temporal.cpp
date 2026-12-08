#include "ridge_temporal.hpp"
#include "ridge_weights.h"

void ridge_temporal_infer(
    const hls_raw_t x_raw[RIDGE_N_FLAT],
    bool reset_state,
    hls_ridge_t y_angles[RIDGE_N_DOFS]
) {
#pragma HLS INTERFACE mode=s_axilite port=return bundle=CTRL
#pragma HLS INTERFACE mode=s_axilite port=x_raw bundle=CTRL
#pragma HLS INTERFACE mode=s_axilite port=reset_state bundle=CTRL
#pragma HLS INTERFACE mode=s_axilite port=y_angles bundle=CTRL

    static hls_ridge_t ring_buf[RIDGE_RING_LEN][RIDGE_N_FLAT];
    static int write_ptr = 0;
    static hls_ridge_t ema_state[RIDGE_N_DOFS];

    if (reset_state) {
        write_ptr = 0;
    }

    // 0. Padronização Z-score da amostra atual e inserção no ring buffer
    for (int i = 0; i < RIDGE_N_FLAT; ++i) {
#pragma HLS PIPELINE II=1
        hls_acc_t diff = hls_acc_t(x_raw[i]) - hls_acc_t(STD_MEAN[i]);
        hls_ridge_t normed = hls_ridge_t(diff * hls_acc_t(STD_INV_SCALE[i]));
        if (reset_state) {
            for (int s = 0; s < RIDGE_RING_LEN; ++s) {
                ring_buf[s][i] = normed;
            }
        } else {
            ring_buf[write_ptr][i] = normed;
        }
    }

    const int idx0 = write_ptr;
    const int idx5 = (write_ptr + RIDGE_RING_LEN - 5) % RIDGE_RING_LEN;
    const int idx10 = (write_ptr + RIDGE_RING_LEN - 10) % RIDGE_RING_LEN;
    const int lag_slots[RIDGE_N_LAGS] = {idx0, idx5, idx10};

    // 1. Camada linear única (1152 -> 5) + 2. OutEMA (alpha = 0.25 = >> 2)
    for (int d = 0; d < RIDGE_N_DOFS; ++d) {
        hls_acc_t acc = hls_acc_t(RIDGE_HEAD_B[d]);
        for (int k = 0; k < RIDGE_N_LAGS; ++k) {
            const int slot = lag_slots[k];
            const int w_base = k * RIDGE_N_FLAT;
            for (int i = 0; i < RIDGE_N_FLAT; ++i) {
#pragma HLS PIPELINE II=1
                acc += hls_acc_t(ring_buf[slot][i]) * hls_acc_t(RIDGE_HEAD_W[w_base + i][d]);
            }
        }
        hls_ridge_t y_raw = hls_ridge_t(acc);
        if (reset_state) {
            ema_state[d] = y_raw;
        } else {
            hls_ridge_t delta = y_raw - ema_state[d];
            ema_state[d] = ema_state[d] + (delta >> 2);
        }
        y_angles[d] = ema_state[d];
    }

    write_ptr = (write_ptr + 1) % RIDGE_RING_LEN;
}
