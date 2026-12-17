/**
 * @file mld_bfm_extract.cpp
 * @brief Extrator Hardware MLD-BFM 96 (Molinari & Elias, 2026 / Wackermann, 1999)
 *        para Vitis HLS 2024.2 (Zybo Z7-20, S_AXI_HP0 + Jacobi Cíclico 4x4).
 */

#include "mld_bfm_extract.hpp"
#if defined(__VITIS_HLS__) || defined(__SYNTHESIS__)
#include <hls_math.h>
namespace mld_math = hls;
#else
#include <cmath>
namespace mld_math = std;
#endif

namespace {

constexpr float kTwoPi = 6.2831853071795864769f;
constexpr float kEps = 1e-12f;

// Índice linear do triângulo superior de matriz simétrica 4x4 (10 elementos)
inline int sym4_idx(int i, int j) {
#pragma HLS INLINE
    constexpr int kRowOff[4] = {0, 4, 7, 9};
    return kRowOff[i] + (j - i);
}

/**
 * @brief Autovalores de matriz simétrica 4x4 via Jacobi Cíclico (4 varreduras fixas).
 */
inline void jacobi_eigvals_4x4(float a[4][4], float eigvals[4]) {
#pragma HLS INLINE
    constexpr int kPairs[6][2] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};

    for (int sweep = 0; sweep < 4; ++sweep) {
        for (int idx = 0; idx < 6; ++idx) {
            const int p = kPairs[idx][0];
            const int q = kPairs[idx][1];
            const float apq = a[p][q];

            if (mld_math::fabs(apq) > kEps) {
                const float app = a[p][p];
                const float aqq = a[q][q];
                const float tau = (aqq - app) / (2.0f * apq);
                const float root = mld_math::sqrt(1.0f + tau * tau);
                const float t = (tau >= 0.0f) ? (1.0f / (tau + root)) : (-1.0f / (-tau + root));
                const float c = 1.0f / mld_math::sqrt(1.0f + t * t);
                const float s = t * c;

                a[p][p] = app - t * apq;
                a[q][q] = aqq + t * apq;
                a[p][q] = 0.0f;
                a[q][p] = 0.0f;

                for (int r = 0; r < 4; ++r) {
                    if (r != p && r != q) {
                        const float arp = a[r][p];
                        const float arq = a[r][q];
                        const float nrp = c * arp - s * arq;
                        const float nrq = s * arp + c * arq;
                        a[r][p] = nrp;
                        a[p][r] = nrp;
                        a[r][q] = nrq;
                        a[q][r] = nrq;
                    }
                }
            }
        }
    }

    for (int i = 0; i < 4; ++i) {
#pragma HLS UNROLL
        eigvals[i] = (a[i][i] > 0.0f) ? a[i][i] : 0.0f;
    }
}

} // namespace

void mld_bfm_extract_core(
    const float emg_window[MLD_WIN_TOTAL],
    float features_out[MLD_N_FEATURES]
) {
    float sum_u[MLD_N_BLOCKS][4];
    float sum_uu[MLD_N_BLOCKS][10];
    float sum_diff2[MLD_N_BLOCKS];
    float prev_u[MLD_N_BLOCKS][4];

    // 1. Zera acumuladores (32 blocos x 19 floats = ~2,4 KB)
    for (int b = 0; b < MLD_N_BLOCKS; ++b) {
#pragma HLS PIPELINE II=1
        sum_diff2[b] = 0.0f;
        for (int k = 0; k < 4; ++k) {
            sum_u[b][k] = 0.0f;
            prev_u[b][k] = 0.0f;
        }
        for (int m = 0; m < 10; ++m) {
            sum_uu[b][m] = 0.0f;
        }
    }

    // 2. Passe único sequencial na janela (308 x 128) -> burst contínuo no barramento AXI
    float row_buf[MLD_N_CHANNELS];
    for (int t = 0; t < MLD_WIN_SAMPLES; ++t) {
        const int base = t * MLD_N_CHANNELS;
        for (int c = 0; c < MLD_N_CHANNELS; ++c) {
#pragma HLS PIPELINE II=1
            row_buf[c] = emg_window[base + c];
        }

        for (int b = 0; b < MLD_N_BLOCKS; ++b) {
#pragma HLS PIPELINE II=1
            const int g = b >> 4;         // 0=EDC, 1=FDS
            const int rem = b & 15;
            const int br = rem >> 2;      // 0..3
            const int bc = rem & 3;       // 0..3
            const int ch0 = g * 64 + (br * 2) * 8 + (bc * 2);

            float u[4];
            u[0] = row_buf[ch0];
            u[1] = row_buf[ch0 + 1];
            u[2] = row_buf[ch0 + 8];
            u[3] = row_buf[ch0 + 9];

            float d2 = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sum_u[b][k] += u[k];
                if (t > 0) {
                    const float df = u[k] - prev_u[b][k];
                    d2 += df * df;
                }
                prev_u[b][k] = u[k];
            }
            sum_diff2[b] += d2;

            for (int i = 0; i < 4; ++i) {
                for (int j = i; j < 4; ++j) {
                    sum_uu[b][sym4_idx(i, j)] += u[i] * u[j];
                }
            }
        }
    }

    // 3. Finaliza Sigma, Phi e Omega (Jacobi 4x4) para cada um dos 32 blocos
    const float inv_t = 1.0f / static_cast<float>(MLD_WIN_SAMPLES);
    const float inv_diff_den = 1.0f / static_cast<float>(4 * (MLD_WIN_SAMPLES - 1));
    const float phi_scale = MLD_FS_HZ / kTwoPi;

    for (int b = 0; b < MLD_N_BLOCKS; ++b) {
        float mu[4];
        for (int k = 0; k < 4; ++k) {
#pragma HLS UNROLL
            mu[k] = sum_u[b][k] * inv_t;
        }

        float cov[4][4];
        for (int i = 0; i < 4; ++i) {
            for (int j = i; j < 4; ++j) {
                const float cij = sum_uu[b][sym4_idx(i, j)] * inv_t - mu[i] * mu[j];
                cov[i][j] = cij;
                cov[j][i] = cij;
            }
        }

        const float field_power = 0.25f * (cov[0][0] + cov[1][1] + cov[2][2] + cov[3][3]);
        const float sigma = (field_power > 0.0f) ? mld_math::sqrt(field_power) : 0.0f;

        const float diff_power = sum_diff2[b] * inv_diff_den;
        const float phi = (field_power > kEps)
            ? (phi_scale * mld_math::sqrt(diff_power / field_power))
            : 0.0f;

        float eigvals[4];
        jacobi_eigvals_4x4(cov, eigvals);
        const float total_var = eigvals[0] + eigvals[1] + eigvals[2] + eigvals[3];

        float omega = 1.0f;
        if (total_var > kEps) {
            float entropy = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const float p = eigvals[i] / total_var;
                if (p > 0.0f) {
                    entropy -= p * mld_math::log(p);
                }
            }
            omega = mld_math::exp(entropy);
        }

        features_out[b] = sigma;
        features_out[MLD_N_BLOCKS + b] = phi;
        features_out[2 * MLD_N_BLOCKS + b] = omega;
    }
}

void mld_bfm_extract_top(
    const float* emg_window,
    float features_out[MLD_N_FEATURES]
) {
#pragma HLS INTERFACE mode=m_axi port=emg_window offset=slave bundle=GMEM depth=39424
#pragma HLS INTERFACE mode=s_axilite port=emg_window bundle=CTRL
#pragma HLS INTERFACE mode=s_axilite port=features_out bundle=CTRL
#pragma HLS INTERFACE mode=s_axilite port=return bundle=CTRL

    mld_bfm_extract_core(emg_window, features_out);
}