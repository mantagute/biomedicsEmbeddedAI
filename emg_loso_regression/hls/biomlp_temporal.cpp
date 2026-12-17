/**
 * @file biomlp_temporal.cpp
 * @brief Kernel Top-Level Vitis HLS da Linha A (`TD_CLASSIC_384`) — BioMLP-Temporal Dual-Stream.
 *
 * Arquitetura em silício (`ap_fixed<18, 8>`, Zybo Z7-20):
 *   x_raw[384] -> Z-score & RingBuffer(BRAM) -> Split EDC/FDS (576 cada)
 *              -> Ramos Paralelos (24+24, ReLU) -> Fusão (48->64, ReLU) -> Head (64->5) + OutEMA (>>2)
 */

#include "biomlp_temporal.hpp"
#include "biomlp_weights.h"
#include "hls_ops.hpp"

void biomlp_temporal_infer(
    const hls_raw_t x_raw[BIO_N_FLAT],
    bool reset_state,
    hls_bio_t y_angles[BIO_N_DOFS]
) {
#pragma HLS INTERFACE mode=s_axilite port=return bundle=CTRL
#pragma HLS INTERFACE mode=s_axilite port=x_raw bundle=CTRL
#pragma HLS INTERFACE mode=s_axilite port=reset_state bundle=CTRL
#pragma HLS INTERFACE mode=s_axilite port=y_angles bundle=CTRL

    static hls_bio_t ring_buf[BIO_RING_LEN][BIO_N_FLAT];
    static int write_ptr = 0;
    static hls_bio_t ema_state[BIO_N_DOFS];

    if (reset_state) {
        write_ptr = 0;
    }

    hls_ops::standardize_and_push_ring<BIO_N_FLAT, BIO_RING_LEN, hls_bio_t>(
        x_raw, STD_MEAN, STD_INV_SCALE, reset_state, write_ptr, ring_buf
    );

    int lag_slots[BIO_N_LAGS];
    hls_ops::compute_lag_slots<BIO_RING_LEN>(write_ptr, lag_slots);

    hls_bio_t x_edc[BIO_BRANCH_IN];
    hls_bio_t x_fds[BIO_BRANCH_IN];
    hls_ops::partition_dual_stream<BIO_N_FLAT, BIO_N_MUSCLE_FEAT, 64, BIO_N_LAGS, BIO_RING_LEN, hls_bio_t>(
        ring_buf, lag_slots, x_edc, x_fds
    );

    write_ptr = (write_ptr + 1) % BIO_RING_LEN;

    hls_bio_t merged[BIO_FUSION_IN];
    hls_ops::dual_stream_branch_relu<BIO_BRANCH_IN, BIO_BRANCH_UNITS, hls_bio_t>(
        x_edc, x_fds, EDC_FC1_W, EDC_FC1_B, FDS_FC1_W, FDS_FC1_B, merged
    );

    hls_bio_t fusion_out[BIO_FUSION_UNITS];
    hls_ops::dense_relu_layer<BIO_FUSION_IN, BIO_FUSION_UNITS, hls_bio_t>(
        merged, FUSION_FC_W, FUSION_FC_B, fusion_out
    );

    hls_ops::dense_linear_ema_layer<BIO_FUSION_UNITS, BIO_N_DOFS, hls_bio_t>(
        fusion_out, REGRESSION_HEAD_W, REGRESSION_HEAD_B, reset_state, ema_state, y_angles
    );
}
