/**
 * @file ridge_temporal.cpp
 * @brief Kernel Top-Level Vitis HLS da Linha A (`TD_CLASSIC_384`) — Ridge-Temporal Linear.
 *
 * Arquitetura em silício (`ap_fixed<16, 8>`, Zybo Z7-20):
 *   x_raw[384] -> Z-score & RingBuffer(BRAM) -> MAC Linear (1152->5) + OutEMA (>>2)
 */

#include "ridge_temporal.hpp"
#include "ridge_weights.h"
#include "hls_ops.hpp"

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

    hls_ops::standardize_and_push_ring<RIDGE_N_FLAT, RIDGE_RING_LEN, hls_ridge_t>(
        x_raw, STD_MEAN, STD_INV_SCALE, reset_state, write_ptr, ring_buf
    );

    int lag_slots[RIDGE_N_LAGS];
    hls_ops::compute_lag_slots<RIDGE_RING_LEN>(write_ptr, lag_slots);

    hls_ops::ridge_lagged_ema_layer<RIDGE_N_FLAT, RIDGE_N_LAGS, RIDGE_RING_LEN, RIDGE_N_DOFS, hls_ridge_t>(
        ring_buf, lag_slots, RIDGE_HEAD_W, RIDGE_HEAD_B, reset_state, ema_state, y_angles
    );

    write_ptr = (write_ptr + 1) % RIDGE_RING_LEN;
}
