#ifndef SLATEQUANT_CPU_QUANTIZE_H
#define SLATEQUANT_CPU_QUANTIZE_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace slatequant::cpu {

struct ActivationQuantization {
  const float *values;
  std::uint8_t *codes;
  float *scales;
  std::int32_t *zero_points;
  std::size_t rows;
  std::size_t inputs;
  std::size_t groups;
  int width;
};

inline constexpr std::size_t MaxZeroedColumns = 32;
inline constexpr int MaxZeroedGroupWidth = 512;

struct ZeroedColumns {
  std::array<std::size_t, MaxZeroedColumns> positions;
  std::size_t count = 0;
};

inline bool finite_activations(const float *values, std::size_t count) {
  std::size_t index = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
  // Shifting away the sign orders the bit patterns by magnitude. Both
  // infinities and NaNs reach the first nonfinite encoding.
  constexpr std::uint32_t first_nonfinite = 0xff000000U;
  for (; count - index >= 32;) {
    const auto end = index + 32;
    auto largest = vdupq_n_u32(0);
    for (; index < end; index += 4) {
      const auto bits = vreinterpretq_u32_f32(vld1q_f32(values + index));
      largest = vmaxq_u32(largest, vshlq_n_u32(bits, 1));
    }
    if (vmaxvq_u32(largest) >= first_nonfinite) {
      return false;
    }
  }
  for (; count - index >= 4; index += 4) {
    const auto bits = vreinterpretq_u32_f32(vld1q_f32(values + index));
    if (vmaxvq_u32(vshlq_n_u32(bits, 1)) >= first_nonfinite) {
      return false;
    }
  }
#endif
  for (; index < count; ++index) {
    if (!std::isfinite(values[index])) {
      return false;
    }
  }
  return true;
}

inline int round_bounded(double value, int limit) {
  if (!(value > -limit)) {
    return -limit;
  }
  if (value >= limit) {
    return limit;
  }
  const int integer = int(value);
  const auto fraction = value - integer;
  if (fraction > 0.5 || (fraction == 0.5 && integer % 2)) {
    return integer + 1;
  }
  if (fraction < -0.5 || (fraction == -0.5 && integer % 2)) {
    return integer - 1;
  }
  return integer;
}

struct RowRange {
  float lower = 0.0F;
  float upper = 0.0F;
};

template <bool Affine>
inline RowRange activation_range(const float *values, int width) {
  RowRange range;
  int index = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
  auto lower = vdupq_n_f32(0.0F);
  auto upper = vdupq_n_f32(0.0F);
  for (; index + 4 <= width; index += 4) {
    const auto input = vld1q_f32(values + index);
    if constexpr (Affine) {
      lower = vminq_f32(lower, input);
      upper = vmaxq_f32(upper, input);
    } else {
      upper = vmaxq_f32(upper, vabsq_f32(input));
    }
  }
  if constexpr (Affine) {
    range.lower = vminvq_f32(lower);
  }
  range.upper = vmaxvq_f32(upper);
#endif
  for (; index < width; ++index) {
    if constexpr (Affine) {
      range.lower = std::min(range.lower, values[index]);
      range.upper = std::max(range.upper, values[index]);
    } else {
      range.upper = std::max(range.upper, std::fabs(values[index]));
    }
  }
  return range;
}

#if defined(__aarch64__) && defined(__ARM_NEON)
template <bool Affine>
inline int16x4_t quantize_four(float32x4_t values, float scale, int zero,
                               int shift, int limit) {
  if constexpr (Affine) {
    const auto denominator = vdupq_n_f64(scale);
    const auto first = vcvtnq_s64_f64(
        vdivq_f64(vcvt_f64_f32(vget_low_f32(values)), denominator));
    const auto second = vcvtnq_s64_f64(
        vdivq_f64(vcvt_f64_f32(vget_high_f32(values)), denominator));
    const auto rounded = vcombine_s32(vmovn_s64(first), vmovn_s64(second));
    const auto shifted = vaddq_s32(rounded, vdupq_n_s32(zero));
    const auto clipped =
        vminq_s32(vmaxq_s32(shifted, vdupq_n_s32(0)), vdupq_n_s32(limit));
    return vmovn_s32(vsubq_s32(clipped, vdupq_n_s32(shift)));
  }
  const auto rounded = vcvtnq_s32_f32(vdivq_f32(values, vdupq_n_f32(scale)));
  return vmovn_s32(
      vminq_s32(vmaxq_s32(rounded, vdupq_n_s32(-limit)), vdupq_n_s32(limit)));
}

inline void store_eight_a4(std::uint8_t *codes, int8x8_t values) {
  const auto nibbles = vand_u8(vreinterpret_u8_s8(values), vdup_n_u8(15));
  const auto low = vuzp1_u8(nibbles, nibbles);
  const auto high = vuzp2_u8(nibbles, nibbles);
  std::uint8_t bytes[8];
  vst1_u8(bytes, vorr_u8(low, vshl_n_u8(high, 4)));
  std::memcpy(codes, bytes, 4);
}
#endif

template <bool Affine, bool Packed, int Bits>
inline void quantize_group(const float *values, int live, int width,
                           std::uint8_t *codes, float &scale,
                           std::int32_t *zero_point) {
  constexpr int shift = 1 << (Bits - 1);
  constexpr int limit = Affine ? 2 * shift - 1 : shift - 1;
  constexpr float smallest = std::numeric_limits<float>::min();
  const auto range = activation_range<Affine>(values, live);
  int zero = shift;
  scale = 1.0F;
  if constexpr (Affine) {
    if (range.upper != range.lower) {
      const auto span = double(range.upper) - range.lower;
      scale = float(std::max(span / limit, double(smallest)));
      zero = round_bounded(-double(range.lower) / scale, limit);
    }
    *zero_point = zero - shift;
  } else if (range.upper != 0.0F) {
    scale = std::max(range.upper / limit, smallest);
  }

  int index = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
  if constexpr (!Affine) {
    for (; index + 8 <= live; index += 8) {
      const auto first = quantize_four<false>(vld1q_f32(values + index), scale,
                                              zero, shift, limit);
      const auto second = quantize_four<false>(vld1q_f32(values + index + 4),
                                               scale, zero, shift, limit);
      const auto lanes = vmovn_s16(vcombine_s16(first, second));
      if constexpr (Packed) {
        store_eight_a4(codes + index / 2, lanes);
      } else {
        vst1_u8(codes + index, vreinterpret_u8_s8(lanes));
      }
    }
  }
  for (; index + 4 <= live; index += 4) {
    const auto input = vld1q_f32(values + index);
    std::int16_t lanes[4];
    vst1_s16(lanes, quantize_four<Affine>(input, scale, zero, shift, limit));
    if constexpr (Packed) {
      codes[index / 2] = std::uint8_t((lanes[0] & 15) + 16 * (lanes[1] & 15));
      codes[index / 2 + 1] =
          std::uint8_t((lanes[2] & 15) + 16 * (lanes[3] & 15));
    } else {
      for (int lane = 0; lane < 4; ++lane) {
        codes[index + lane] = std::uint8_t(lanes[lane]);
      }
    }
  }
#endif
  for (; index < width; ++index) {
    const auto x = index < live ? values[index] : 0.0F;
    int code;
    if constexpr (Affine) {
      code =
          std::clamp(round_bounded(double(x) / scale, limit) + zero, 0, limit) -
          shift;
    } else {
      code = round_bounded(x / scale, limit);
    }
    if constexpr (Packed) {
      if (index % 2) {
        codes[index / 2] |= std::uint8_t((code & 15) << 4);
      } else {
        codes[index / 2] = std::uint8_t(code & 15);
      }
    } else {
      codes[index] = std::uint8_t(code);
    }
  }
}

template <bool Affine, bool Packed, int Bits = Packed ? 4 : 8,
          bool ZeroResiduals = false>
inline void quantize_rows(const ActivationQuantization &input,
                          const ZeroedColumns *columns = nullptr) {
  static_assert(Bits == 4 || Bits == 8);
  static_assert(!Packed || Bits == 4);
  const auto width = std::size_t(input.width);
  const auto code_width = Packed ? (width + 1) / 2 : width;
  std::array<float, ZeroResiduals ? MaxZeroedGroupWidth : 0> scratch;
  for (std::size_t row = 0; row < input.rows; ++row) {
    std::size_t residual = 0;
    for (std::size_t group = 0; group < input.groups; ++group) {
      const auto index = row * input.groups + group;
      const auto start = group * width;
      const auto live = int(std::min(width, input.inputs - start));
      const auto *values = input.values + row * input.inputs + start;
      if constexpr (ZeroResiduals) {
        const auto stop = start + std::size_t(live);
        if (residual < columns->count && columns->positions[residual] < stop) {
          std::copy_n(values, live, scratch.data());
          do {
            scratch[columns->positions[residual] - start] = 0.0F;
            ++residual;
          } while (residual < columns->count &&
                   columns->positions[residual] < stop);
          values = scratch.data();
        }
      }
      quantize_group<Affine, Packed, Bits>(
          values, live, input.width, input.codes + index * code_width,
          input.scales[index], Affine ? input.zero_points + index : nullptr);
    }
  }
}

}  // namespace slatequant::cpu

#endif
