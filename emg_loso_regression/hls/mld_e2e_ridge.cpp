/**
 * @file mld_e2e_ridge.cpp
 * @brief Acelerador End-to-End 100% na PL (Zybo Z7-20):
 *        EMG bruto (308x128 via S_AXI_HP0) -> MLD-BFM 96 (Jacobi 4x4)
 *        -> Z-score + RingBuffer -> Ridge-Temporal (288->5) + OutEMA (>>2).
 */

#include "mld_e2e_ridge.hpp"
#include "mld_ridge_weights.h"
#include "hls_ops.hpp"

void mld_e2e_ridge_infer(
    const float* emg_window,
    bool reset_state,
    hls_ridge_t y_angles[MLD_RIDGE_N_DOFS]
) {
#pragma HLS INTERFACE mode=m_axi port=emg_window offset=slave bundle=GMEM depth=39424
#pragma HLS INTERFACE mode=s_axilite port=emg_window bundle=CTRL
#pragma HLS INTERFACE mode=s_axilite port=reset_state bundle=CTRL
#pragma HLS INTERFACE mode=s_axilite port=y_angles bundle=CTRL
#pragma HLS INTERFACE mode=s_axilite port=return bundle=CTRL

    static hls_ridge_t ring_buf[MLD_RIDGE_RING_LEN][MLD_RIDGE_N_FLAT];
    static int write_ptr = 0;
    static hls_ridge_t ema_state[MLD_RIDGE_N_DOFS];

    if (reset_state) {
        write_ptr = 0;
    }

    // Estágio 1 (PL): Extração MLD-BFM 96 direto do EMG bruto via m_axi
    float feats_f[MLD_N_FEATURES];
    mld_bfm_extract_core(emg_window, feats_f);

    hls_raw_t x_raw[MLD_RIDGE_N_FLAT];
    for (int i = 0; i < MLD_RIDGE_N_FLAT; ++i) {
#pragma HLS PIPELINE II=1
        x_raw[i] = hls_raw_t(feats_f[i]);
    }

    // Estágio 2 (PL): Z-score + RingBuffer + Ridge-Temporal (288->5) + OutEMA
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
