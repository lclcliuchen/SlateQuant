#ifndef SLATEQUANT_CPU_MIN_OFFSET_H
#define SLATEQUANT_CPU_MIN_OFFSET_H

#include <array>
#include <cstring>
#include <initializer_list>

#include "_cpu_quantize.h"

namespace slatequant::cpu {
inline std::uint32_t float32_bits(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

inline float float32_from_bits(std::uint32_t bits) {
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

// Match the explicit narrow casts in the Torch CPU quantizer.
template <bool BFloat>
inline float narrow(float value) {
  auto bits = float32_bits(value);
  if constexpr (BFloat) {
    return float32_from_bits((bits + 0x7fffU + ((bits >> 16) & 1U)) &
                             0xffff0000U);
  } else {
    const auto magnitude = bits & 0x7fffffffU;
    const auto sign = bits ^ magnitude;
    if (magnitude >= 0x38800000U) {
      const auto rounded =
          (magnitude + 0xfffU + ((magnitude >> 13) & 1U)) & ~0x1fffU;
      return float32_from_bits(
          sign | (rounded >= 0x47800000U ? 0x7f800000U : rounded));
    }
    // Binary16 subnormals are integer multiples of 2^-24.
    return std::copysign(
        float(round_bounded(std::fabs(value) * 0x1p24F, 1024)) * 0x1p-24F,
        value);
  }
}

#if defined(__aarch64__) && defined(__ARM_NEON)
template <bool BFloat>
inline float32x4_t narrow_four(float32x4_t values) {
  if constexpr (BFloat) {
    const auto bits = vreinterpretq_u32_f32(values);
    const auto parity = vandq_u32(vshrq_n_u32(bits, 16), vdupq_n_u32(1));
    const auto rounded =
        vaddq_u32(vaddq_u32(bits, parity), vdupq_n_u32(0x7fff));
    return vreinterpretq_f32_u32(vandq_u32(rounded, vdupq_n_u32(0xffff0000)));
  }
  return vcvt_f32_f16(vcvt_f16_f32(values));
}

inline uint32x4_t active_four(uint16x4_t lanes) {
  return vcgtq_u32(vmovl_u16(lanes), vdupq_n_u32(0));
}

template <bool CheckFinite, bool AllIncluded>
inline void update_range(float32x4_t &lower, float32x4_t &upper,
                         float32x4_t values, uint32x4_t active,
                         uint32x4_t &largest_bits) {
  constexpr auto inf = std::numeric_limits<float>::infinity();
  if constexpr (AllIncluded) {
    lower = vminq_f32(lower, values);
    upper = vmaxq_f32(upper, values);
  } else {
    lower = vminq_f32(lower, vbslq_f32(active, values, vdupq_n_f32(inf)));
    upper = vmaxq_f32(upper, vbslq_f32(active, values, vdupq_n_f32(-inf)));
  }
  if constexpr (CheckFinite) {
    largest_bits =
        vmaxq_u32(largest_bits, vshlq_n_u32(vreinterpretq_u32_f32(values), 1));
  }
}

template <bool BFloat, int Bits, bool AllIncluded>
inline int16x4_t min_offset_four(float32x4_t values, uint32x4_t active,
                                 float32x4_t minimum, float32x4_t scale) {
  constexpr int shift = 1 << (Bits - 1);
  constexpr int limit = 2 * shift - 1;
  const auto zero = vdupq_n_f32(0.0F);
  auto source_values = values;
  if constexpr (!AllIncluded) {
    source_values = vbslq_f32(active, values, zero);
  }
  const auto source = narrow_four<BFloat>(source_values);
  auto difference_values = vsubq_f32(source, minimum);
  if constexpr (!AllIncluded) {
    difference_values = vbslq_f32(active, difference_values, zero);
  }
  const auto differences = narrow_four<BFloat>(difference_values);
  const auto quotients = narrow_four<BFloat>(vdivq_f32(differences, scale));
  const auto clipped = vminq_f32(quotients, vdupq_n_f32(float(limit)));
  return vmovn_s32(vsubq_s32(vcvtnq_s32_f32(clipped), vdupq_n_s32(shift)));
}
#endif

struct NarrowedRange {
  RowRange range;
  bool finite = true;
};

template <bool BFloat, bool CheckFinite = false, bool AllIncluded = false>
inline NarrowedRange narrowed_range(const float *values,
                                    const std::uint8_t *included, int live) {
  constexpr auto inf = std::numeric_limits<float>::infinity();
  RowRange range{inf, -inf};
  bool finite = true;
  int lane = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
  // Track source finiteness alongside the extrema so min-offset validation
  // does not need a separate pass over the activation rows.
  constexpr std::uint32_t first_nonfinite = 0xff000000U;
  auto lower = vdupq_n_f32(inf);
  auto upper = vdupq_n_f32(-inf);
  auto largest_bits = vdupq_n_u32(0);
  const auto unused_active = vdupq_n_u32(0);
  for (; lane + 8 <= live; lane += 8) {
    if constexpr (AllIncluded) {
      update_range<CheckFinite, true>(lower, upper, vld1q_f32(values + lane),
                                      unused_active, largest_bits);
      update_range<CheckFinite, true>(
          lower, upper, vld1q_f32(values + lane + 4), unused_active,
          largest_bits);
    } else {
      const auto mask = vmovl_u8(vld1_u8(included + lane));
      update_range<CheckFinite, false>(lower, upper,
                                       vld1q_f32(values + lane),
                                       active_four(vget_low_u16(mask)),
                                       largest_bits);
      update_range<CheckFinite, false>(
          lower, upper, vld1q_f32(values + lane + 4),
          active_four(vget_high_u16(mask)), largest_bits);
    }
  }
  range = {vminvq_f32(lower), vmaxvq_f32(upper)};
  if constexpr (CheckFinite) {
    finite = vmaxvq_u32(largest_bits) < first_nonfinite;
  }
#endif
  for (; lane < live; ++lane) {
    const auto value = values[lane];
    if constexpr (CheckFinite) {
      if (!std::isfinite(value)) {
        finite = false;
      }
    }
    bool active = AllIncluded;
    if constexpr (!AllIncluded) {
      active = included[lane] != 0;
    }
    if (active) {
      range.lower = std::min(range.lower, value);
      range.upper = std::max(range.upper, value);
    }
  }
  if (range.lower == inf && range.upper == -inf) {
    return {{}, finite};
  }
  // Narrowing preserves the order of active values. Validate signed zero ties
  // after both extrema have been converted to the requested precision.
  return {{narrow<BFloat>(range.lower), narrow<BFloat>(range.upper)}, finite};
}

template <bool BFloat, bool AllIncluded = false>
inline bool ambiguous_zero(const float *values, const std::uint8_t *included,
                           int live, float minimum) {
  if (minimum != 0.0F) {
    return false;
  }
  const bool negative = std::signbit(minimum);
  for (int lane = 0; lane < live; ++lane) {
    bool active = AllIncluded;
    if constexpr (!AllIncluded) {
      active = included[lane] != 0;
    }
    if (active && negative != std::signbit(values[lane]) &&
        narrow<BFloat>(values[lane]) == 0.0F) {
      return true;
    }
  }
  return false;
}

template <bool BFloat, int Bits, bool AllIncluded = false>
inline void write_min_offset_group(const float *values,
                                   const std::uint8_t *included, int live,
                                   int width, bool packed, float minimum,
                                   float scale, std::uint8_t *codes) {
  constexpr int shift = 1 << (Bits - 1);
  constexpr int limit = 2 * shift - 1;
  auto lane = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
  const auto lower = vdupq_n_f32(minimum);
  const auto step = vdupq_n_f32(scale);
  const auto unused_active = vdupq_n_u32(0);
  for (; lane + 8 <= live; lane += 8) {
    int16x4_t first;
    int16x4_t second;
    if constexpr (AllIncluded) {
      first = min_offset_four<BFloat, Bits, true>(
          vld1q_f32(values + lane), unused_active, lower, step);
      second = min_offset_four<BFloat, Bits, true>(
          vld1q_f32(values + lane + 4), unused_active, lower, step);
    } else {
      const auto mask = vmovl_u8(vld1_u8(included + lane));
      first = min_offset_four<BFloat, Bits, false>(
          vld1q_f32(values + lane), active_four(vget_low_u16(mask)), lower,
          step);
      second = min_offset_four<BFloat, Bits, false>(
          vld1q_f32(values + lane + 4), active_four(vget_high_u16(mask)),
          lower, step);
    }
    const auto bytes = vmovn_s16(vcombine_s16(first, second));
    if (packed) {
      store_eight_a4(codes + lane / 2, bytes);
    } else {
      vst1_s8(reinterpret_cast<std::int8_t *>(codes + lane), bytes);
    }
  }
#endif
  for (; lane < width; ++lane) {
    int code = -shift;
    bool active = lane < live;
    if constexpr (!AllIncluded) {
      active = active && included[lane] != 0;
    }
    if (active) {
      const auto value = narrow<BFloat>(values[lane]);
      const auto difference = narrow<BFloat>(value - minimum);
      const auto quotient = narrow<BFloat>(difference / scale);
      code += round_bounded(quotient, limit);
    }
    if (!packed) {
      codes[lane] = std::uint8_t(code);
    } else if (lane % 2) {
      codes[lane / 2] |= std::uint8_t((code & 15) << 4);
    } else {
      codes[lane / 2] = std::uint8_t(code & 15);
    }
  }
}

enum class MinOffsetStatus { Success, Invalid, InvalidSource, SignedZeroTie };

template <bool BFloat, int Bits, bool AllIncluded>
MinOffsetStatus quantize_min_offset_rows_impl(
    const ActivationQuantization &input, const std::uint8_t *included,
    float *minimums, bool packed) {
  constexpr int shift = 1 << (Bits - 1);
  constexpr int limit = 2 * shift - 1;
  const auto width = std::size_t(input.width);
  const auto code_width = packed ? (width + 1) / 2 : width;
  struct GroupMetadata {
    float minimum;
    float scale;
  };
  // Keep one bounded cache (64 KiB) large enough for common row tiles.
  constexpr std::size_t max_cached_groups = MaxCachedGroupMetadata;
  std::array<GroupMetadata, max_cached_groups> cache;
  const bool use_cache =
      input.rows != 0 && input.groups <= max_cached_groups / input.rows;
  bool ambiguous = false;
  bool invalid = false;
  bool source_invalid = false;
  // Validate every group before writing any output, reusing metadata when it
  // fits in the bounded cache. Source finiteness is collected in this pass.
  for (std::size_t row = 0; row < input.rows; ++row) {
    for (std::size_t group = 0; group < input.groups; ++group) {
      const auto index = row * input.groups + group;
      const auto offset = group * width;
      const auto live = int(std::min(width, input.inputs - offset));
      const auto *values = input.values + row * input.inputs + offset;
      const auto *mask = included + offset;
      const auto narrowed =
          narrowed_range<BFloat, true, AllIncluded>(values, mask, live);
      if (!narrowed.finite) {
        source_invalid = true;
        continue;
      }
      const auto range = narrowed.range;
      const auto span = range.upper - range.lower;
      const auto scale = narrow<BFloat>(std::max(span / limit, 1e-6F));
      if (!std::isfinite(range.lower) || !std::isfinite(range.upper) ||
          !std::isfinite(scale) ||
          !std::isfinite(narrow<BFloat>(narrow<BFloat>(span) / scale))) {
        invalid = true;
        continue;
      }
      ambiguous |= ambiguous_zero<BFloat, AllIncluded>(
          values, mask, live, range.lower);
      if (use_cache) {
        cache[index] = {range.lower, scale};
      }
    }
  }
  if (source_invalid) {
    return MinOffsetStatus::InvalidSource;
  }
  if (invalid) {
    return MinOffsetStatus::Invalid;
  }
  if (ambiguous) {
    return MinOffsetStatus::SignedZeroTie;
  }
  for (std::size_t row = 0; row < input.rows; ++row) {
    for (std::size_t group = 0; group < input.groups; ++group) {
      const auto index = row * input.groups + group;
      const auto offset = group * width;
      const auto live = int(std::min(width, input.inputs - offset));
      const auto *values = input.values + row * input.inputs + offset;
      const auto *mask = included + offset;
      GroupMetadata group_metadata;
      if (use_cache) {
        group_metadata = cache[index];
      } else {
        const auto range =
            narrowed_range<BFloat, false, AllIncluded>(values, mask, live)
                .range;
        const auto span = range.upper - range.lower;
        group_metadata = {
            range.lower, narrow<BFloat>(std::max(span / limit, 1e-6F))};
      }
      minimums[index] = group_metadata.minimum;
      input.scales[index] = group_metadata.scale;
      input.zero_points[index] = -shift;
      write_min_offset_group<BFloat, Bits, AllIncluded>(
          values, mask, live, input.width, packed, group_metadata.minimum,
          group_metadata.scale, input.codes + index * code_width);
    }
  }
  return MinOffsetStatus::Success;
}

template <bool BFloat, int Bits>
MinOffsetStatus quantize_min_offset_rows(const ActivationQuantization &input,
                                         const std::uint8_t *included,
                                         float *minimums, bool packed) {
  bool all_included = true;
  for (std::size_t index = 0; index < input.inputs; ++index) {
    if (!included[index]) {
      all_included = false;
      break;
    }
  }
  if (all_included) {
    return quantize_min_offset_rows_impl<BFloat, Bits, true>(
        input, included, minimums, packed);
  }
  return quantize_min_offset_rows_impl<BFloat, Bits, false>(
      input, included, minimums, packed);
}

}  // namespace slatequant::cpu

#endif
