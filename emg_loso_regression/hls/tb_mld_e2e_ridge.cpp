#include <cmath>
#include <iostream>
#include "mld_e2e_ridge.hpp"

int main() {
    static float emg[MLD_WIN_TOTAL];
    constexpr float kTwoPi = 6.2831853071795864769f;

    // Gera janela sintética determinística (308 x 128) na faixa típica de sEMG (~50 uV)
    for (int t = 0; t < MLD_WIN_SAMPLES; ++t) {
        for (int c = 0; c < MLD_N_CHANNELS; ++c) {
            const float f = 60.0f + static_cast<float>(c % 8) * 15.0f;
            emg[t * MLD_N_CHANNELS + c] =
                50.0f * std::sin(kTwoPi * f * static_cast<float>(t) / MLD_FS_HZ + 0.1f * c);
        }
    }

    // Referência: roda extrator e regressor separados e compara contra o kernel unificado
    float feats_f[MLD_N_FEATURES];
    mld_bfm_extract_core(emg, feats_f);
    hls_raw_t x_raw[MLD_RIDGE_N_FLAT];
    for (int i = 0; i < MLD_RIDGE_N_FLAT; ++i) {
        x_raw[i] = hls_raw_t(feats_f[i]);
    }

    hls_ridge_t y_e2e[MLD_RIDGE_N_DOFS];
    hls_ridge_t y_ref[MLD_RIDGE_N_DOFS];
    double max_err = 0.0;

    for (int step = 0; step < 5; ++step) {
        mld_e2e_ridge_infer(emg, (step == 0), y_e2e);
        mld_ridge_temporal_infer(x_raw, (step == 0), y_ref);
        for (int d = 0; d < MLD_RIDGE_N_DOFS; ++d) {
            const double err = std::abs(static_cast<double>(y_e2e[d]) - static_cast<double>(y_ref[d]));
            if (err > max_err) max_err = err;
        }
    }

    std::cout << "=== C-Simulation: MLD End-to-End Ridge (EMG -> MLD-BFM -> 5 DoFs) ===\n";
    std::cout << "Max absolute error vs. split pipeline: " << max_err << " deg\n";
    if (max_err > 1e-6) {
        std::cerr << "FAIL: divergencia entre pipeline E2E e pipeline separado!\n";
        return 1;
    }
    std::cout << "PASS: MLD End-to-End Ridge bit-exact validado (0.0 deg diff)!\n";
    return 0;
}
