#include "biomlp_temporal.hpp"
#include "biomlp_weights.h"

namespace {

inline hls_bio_t relu_bio(hls_acc_t val) {
    return (val > hls_acc_t(0)) ? hls_bio_t(val) : hls_bio_t(0);
}

} // namespace

void biomlp_temporal_infer(
    const hls_raw_t x_raw[BIO_N_FLAT],
    bool reset_state,
    hls_bio_t y_angles[BIO_N_DOFS]
) {
#pragma HLS INTERFACE mode=s_axilite port=return bundle=CTRL
#pragma HLS INTERFACE mode=s_axilite port=x_raw bundle=CTRL
#pragma HLS INTERFACE mode=s_axilite port=reset_state bundle=CTRL
#pragma HLS INTERFACE mode=s_axilite port=y_angles bundle=CTRL

    // Estado persistente em BRAM/registradores entre chamadas a 100 Hz
    static hls_bio_t ring_buf[BIO_RING_LEN][BIO_N_FLAT];
    static int write_ptr = 0;
    static hls_bio_t ema_state[BIO_N_DOFS];

    if (reset_state) {
        write_ptr = 0;
    }

    // 0. Padronização Z-score da amostra atual e inserção no ring buffer
    for (int i = 0; i < BIO_N_FLAT; ++i) {
#pragma HLS PIPELINE II=1
        hls_acc_t diff = hls_acc_t(x_raw[i]) - hls_acc_t(STD_MEAN[i]);
        hls_bio_t normed = hls_bio_t(diff * hls_acc_t(STD_INV_SCALE[i]));
        if (reset_state) {
            for (int s = 0; s < BIO_RING_LEN; ++s) {
                ring_buf[s][i] = normed;
            }
        } else {
            ring_buf[write_ptr][i] = normed;
        }
    }

    const int idx0 = write_ptr;
    const int idx5 = (write_ptr + BIO_RING_LEN - 5) % BIO_RING_LEN;
    const int idx10 = (write_ptr + BIO_RING_LEN - 10) % BIO_RING_LEN;
    const int lag_slots[BIO_N_LAGS] = {idx0, idx5, idx10};

    // 1. Particionamento anatômico EDC (0..63) vs FDS (64..127) nos 3 blocos temporais
    hls_bio_t x_edc[BIO_BRANCH_IN];
    hls_bio_t x_fds[BIO_BRANCH_IN];
    for (int k = 0; k < BIO_N_LAGS; ++k) {
        const int slot = lag_slots[k];
        for (int feat = 0; feat < 3; ++feat) {
            for (int ch = 0; ch < 64; ++ch) {
#pragma HLS PIPELINE II=1
                const int out_idx = k * BIO_N_MUSCLE_FEAT + feat * 64 + ch;
                const int src_base = feat * 128;
                x_edc[out_idx] = ring_buf[slot][src_base + ch];
                x_fds[out_idx] = ring_buf[slot][src_base + 64 + ch];
            }
        }
    }

    write_ptr = (write_ptr + 1) % BIO_RING_LEN;

    // 2. Ramos paralelos EDC e FDS (BN já fundido nos pesos e biases)
    hls_bio_t edc_out[BIO_BRANCH_UNITS];
    hls_bio_t fds_out[BIO_BRANCH_UNITS];
    for (int j = 0; j < BIO_BRANCH_UNITS; ++j) {
        hls_acc_t acc_e = hls_acc_t(EDC_FC1_B[j]);
        hls_acc_t acc_f = hls_acc_t(FDS_FC1_B[j]);
        for (int i = 0; i < BIO_BRANCH_IN; ++i) {
#pragma HLS PIPELINE II=1
            acc_e += hls_acc_t(x_edc[i]) * hls_acc_t(EDC_FC1_W[i][j]);
            acc_f += hls_acc_t(x_fds[i]) * hls_acc_t(FDS_FC1_W[i][j]);
        }
        edc_out[j] = relu_bio(acc_e);
        fds_out[j] = relu_bio(acc_f);
    }

    // 3. Camada de fusão agonista-antagonista (48 -> 64 + ReLU)
    hls_bio_t merged[BIO_FUSION_IN];
    for (int j = 0; j < BIO_BRANCH_UNITS; ++j) {
#pragma HLS PIPELINE II=1
        merged[j] = edc_out[j];
        merged[BIO_BRANCH_UNITS + j] = fds_out[j];
    }

    hls_bio_t fusion_out[BIO_FUSION_UNITS];
    for (int j = 0; j < BIO_FUSION_UNITS; ++j) {
        hls_acc_t acc = hls_acc_t(FUSION_FC_B[j]);
        for (int i = 0; i < BIO_FUSION_IN; ++i) {
#pragma HLS PIPELINE II=1
            acc += hls_acc_t(merged[i]) * hls_acc_t(FUSION_FC_W[i][j]);
        }
        fusion_out[j] = relu_bio(acc);
    }

    // 4. Cabeça linear (64 -> 5) + 5. OutEMA (alpha = 0.25 = >> 2, zero DSPs)
    for (int d = 0; d < BIO_N_DOFS; ++d) {
        hls_acc_t acc = hls_acc_t(REGRESSION_HEAD_B[d]);
        for (int j = 0; j < BIO_FUSION_UNITS; ++j) {
#pragma HLS PIPELINE II=1
            acc += hls_acc_t(fusion_out[j]) * hls_acc_t(REGRESSION_HEAD_W[j][d]);
        }
        hls_bio_t y_raw = hls_bio_t(acc);
        if (reset_state) {
            ema_state[d] = y_raw;
        } else {
            hls_bio_t delta = y_raw - ema_state[d];
            ema_state[d] = ema_state[d] + (delta >> 2);
        }
        y_angles[d] = ema_state[d];
    }
}
