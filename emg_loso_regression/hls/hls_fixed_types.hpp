#ifndef HLS_FIXED_TYPES_HPP
#define HLS_FIXED_TYPES_HPP

// Em Vitis/Vivado HLS usa o header oficial <ap_fixed.h>.
// Fora do Vitis HLS (ex.: validação local com clang++/g++), usa um emulador
// bit-accurate de ap_fixed<W, I, AP_RND, AP_SAT> para rodar o testbench C++.
#if defined(__VITIS_HLS__) || defined(__SYNTHESIS__) || __has_include(<ap_fixed.h>)
#include <ap_fixed.h>
#else
#include <algorithm>
#include <cmath>

enum ap_q_mode { AP_RND = 0, AP_RND_INF = 3, AP_TRN = 5 };
enum ap_o_mode { AP_SAT = 0, AP_WRAP = 1 };

template <int W, int I, ap_q_mode Q = AP_RND, ap_o_mode O = AP_SAT>
class ap_fixed {
private:
    double val_;
    static constexpr double quantize(double x) {
        const double step = std::ldexp(1.0, -(W - I));
        const double min_v = -std::ldexp(1.0, I - 1);
        const double max_v = std::ldexp(1.0, I - 1) - step;
        // AP_RND = half-up (+inf), AP_RND_INF = half-away-from-zero (std::round),
        // AP_TRN = floor -- mesma semantica do <ap_fixed.h> real.
        double q = (Q == AP_RND_INF) ? std::round(x / step) * step
                 : (Q == AP_RND)     ? std::floor(x / step + 0.5) * step
                                     : std::floor(x / step) * step;
        return std::clamp(q, min_v, max_v);
    }

public:
    ap_fixed() : val_(0.0) {}
    ap_fixed(double v) : val_(quantize(v)) {}
    ap_fixed(float v) : val_(quantize(static_cast<double>(v))) {}
    ap_fixed(int v) : val_(quantize(static_cast<double>(v))) {}
    template <int W2, int I2, ap_q_mode Q2, ap_o_mode O2>
    ap_fixed(const ap_fixed<W2, I2, Q2, O2>& other) : val_(quantize(static_cast<double>(other))) {}

    explicit operator double() const { return val_; }
    explicit operator float() const { return static_cast<float>(val_); }

    ap_fixed operator+(const ap_fixed& rhs) const { return ap_fixed(val_ + rhs.val_); }
    ap_fixed operator-(const ap_fixed& rhs) const { return ap_fixed(val_ - rhs.val_); }
    ap_fixed operator*(const ap_fixed& rhs) const { return ap_fixed(val_ * rhs.val_); }
    ap_fixed& operator+=(const ap_fixed& rhs) { val_ = quantize(val_ + rhs.val_); return *this; }
    ap_fixed operator>>(int shift) const { return ap_fixed(std::ldexp(val_, -shift)); }
    bool operator>(const ap_fixed& rhs) const { return val_ > rhs.val_; }
};
#endif

// Faixa dinâmica validada no dataset HD-sEMG (Sub001..Sub021):
// - x_raw / STD_MEAN chegam a ~355 -> ap_fixed<24, 12> ([-2048, +2048), zero saturação)
// - BioMLP-Temporal: ap_fixed<18, 8> (nativo 25x18 / 27x18 nos DSP48E1/E2, erro 0.01°)
// - Ridge-Temporal:  ap_fixed<16, 8> (zero degradação vs float32)
// - Acumulador MAC:  ap_fixed<32, 16> (zero overflow intermediário)
// AP_RND_INF (half-away-from-zero) casa bit-a-bit com o golden Python
// (_q_half_away / std::round). Com AP_RND (half-up) o Vitis diverge 1 LSB na
// padronizacao -> 0.2695 deg no Ridge (peso max 69.81).
typedef ap_fixed<24, 12, AP_RND_INF, AP_SAT> hls_raw_t;
typedef ap_fixed<18, 8, AP_RND_INF, AP_SAT> hls_bio_t;
typedef ap_fixed<16, 8, AP_RND_INF, AP_SAT> hls_ridge_t;
typedef ap_fixed<32, 16, AP_RND_INF, AP_SAT> hls_acc_t;

#endif // HLS_FIXED_TYPES_HPP
