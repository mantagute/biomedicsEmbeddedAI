/**
 * @file mld_ridge_temporal.cpp
 * @brief Kernel Top-Level Vitis HLS da Linha B (`MLD_BFM_96`) — Ridge-Temporal Linear.
 *
 * Arquitetura em silício (`ap_fixed<16, 8>`, compressão 4x frente à Linha A):
 *   x_raw[96] -> Z-score & RingBuffer(BRAM) -> MAC Linear (288->5) + OutEMA (>>2)
 */

#include "mld_ridge_temporal.hpp"
#include "mld_ridge_weights.h"
#include "hls_ops.hpp"

void mld_ridge_temporal_infer(
    const hls_raw_t x_raw[MLD_RIDGE_N_FLAT],
    bool reset_state,
    hls_ridge_t y_angles[MLD_RIDGE_N_DOFS]
) {
#pragma HLS INTERFACE mode=s_axilite port=return bundle=CTRL
#pragma HLS INTERFACE mode=s_axilite port=x_raw bundle=CTRL
#pragma HLS INTERFACE mode=s_axilite port=reset_state bundle=CTRL
#pragma HLS INTERFACE mode=s_axilite port=y_angles bundle=CTRL

    static hls_ridge_t ring_buf[MLD_RIDGE_RING_LEN][MLD_RIDGE_N_FLAT];
    static int write_ptr = 0;
    static hls_ridge_t ema_state[MLD_RIDGE_N_DOFS];

    if (reset_state) {
        write_ptr = 0;
    }

    hls_ops::standardize_and_push_ring<MLD_RIDGE_N_FLAT, MLD_RIDGE_RING_LEN, hls_ridge_t>(
        x_raw, STD_MEAN, STD_INV_SCALE, reset_state, write_ptr, ring_buf
    );

    int lag_slots[MLD_RIDGE_N_LAGS];
    hls_ops::compute_lag_slots<MLD_RIDGE_RING_LEN>(write_ptr, lag_slots);

    hls_ops::ridge_lagged_ema_layer<
        MLD_RIDGE_N_FLAT,
        MLD_RIDGE_N_LAGS,
        MLD_RIDGE_RING_LEN,
        MLD_RIDGE_N_DOFS,
        hls_ridge_t
    >(ring_buf, lag_slots, RIDGE_HEAD_W, RIDGE_HEAD_B, reset_state, ema_state, y_angles);

    write_ptr = (write_ptr + 1) % MLD_RIDGE_RING_LEN;
}
