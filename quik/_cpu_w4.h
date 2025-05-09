#ifndef QUIK_CPU_W4_H
#define QUIK_CPU_W4_H

#include <algorithm>
#include <cstddef>
#include <cstdint>

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#endif

namespace quik::cpu {

struct RowProjection {
  const std::uint8_t *activations;
  const std::uint8_t *weights;
  const float *activation_scales;
  const float *weight_scales;
  const std::int32_t *zero_points;
  const float *minimums;
  double *result;
  std::size_t inputs;
  std::size_t outputs;
  std::size_t groups;
  int width;
};

inline int signed_nibble(std::uint8_t byte, int shift) {
  return (((byte >> shift) & 15) ^ 8) - 8;
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
inline int8x16x2_t unpack_nibbles(uint8x16_t bytes) {
  const auto low = vreinterpretq_s8_u8(vshlq_n_u8(bytes, 4));
  const auto high = vreinterpretq_s8_u8(bytes);
  return {{vshrq_n_s8(low, 4), vshrq_n_s8(high, 4)}};
}
#endif

template <bool PackedActivation, bool WeightSum>
inline void row_products(const std::uint8_t *weights,
                         const std::uint8_t *activations, int width,
                         std::int32_t &dot, std::int32_t &weight_sum) {
  const auto *signed_activations =
      reinterpret_cast<const std::int8_t *>(activations);
  const auto pairs = width / 2;
  int pair = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
  int32x4_t products = vdupq_n_s32(0);
  for (; pair + 16 <= pairs; pair += 16) {
    const auto weight = unpack_nibbles(vld1q_u8(weights + pair));
    int8x16x2_t activation;
    if constexpr (PackedActivation) {
      activation = unpack_nibbles(vld1q_u8(activations + pair));
    } else {
      activation = vld2q_s8(signed_activations + 2 * pair);
    }
    products = vdotq_s32(products, weight.val[0], activation.val[0]);
    products = vdotq_s32(products, weight.val[1], activation.val[1]);
    if constexpr (WeightSum) {
      weight_sum +=
          int(vaddvq_s8(weight.val[0])) + int(vaddvq_s8(weight.val[1]));
    }
  }
  dot += vaddvq_s32(products);
#endif
  for (; pair < pairs; ++pair) {
    const auto low_weight = signed_nibble(weights[pair], 0);
    const auto high_weight = signed_nibble(weights[pair], 4);
    const int low_activation = PackedActivation
                                   ? signed_nibble(activations[pair], 0)
                                   : signed_activations[2 * pair];
    const int high_activation = PackedActivation
                                    ? signed_nibble(activations[pair], 4)
                                    : signed_activations[2 * pair + 1];
    dot += low_weight * low_activation + high_weight * high_activation;
    if constexpr (WeightSum) {
      weight_sum += low_weight + high_weight;
    }
  }
  if (width % 2) {
    const int weight = signed_nibble(weights[pairs], 0);
    const int activation = PackedActivation
                               ? signed_nibble(activations[pairs], 0)
                               : signed_activations[2 * pairs];
    dot += weight * activation;
    if constexpr (WeightSum) {
      weight_sum += weight;
    }
  }
}

template <bool PackedActivation, bool WeightSum>
inline void project_row(const RowProjection &row) {
  const auto packed_width = std::size_t((row.width + 1) / 2);
  const auto width = std::size_t(row.width);
  const auto activation_stride = PackedActivation ? packed_width : width;
  for (std::size_t output = 0; output < row.outputs; ++output) {
    double accumulated = 0.0;
    for (std::size_t group = 0; group < row.groups; ++group) {
      const auto index = output * row.groups + group;
      const auto lanes = int(std::min(width, row.inputs - group * width));
      std::int32_t dot = 0;
      std::int32_t weight_sum = 0;
      row_products<PackedActivation, WeightSum>(
          row.weights + index * packed_width,
          row.activations + group * activation_stride, lanes, dot, weight_sum);
      std::int64_t corrected = dot;
      if constexpr (WeightSum) {
        corrected -= std::int64_t(row.zero_points[group]) * weight_sum;
      }
      double scaled = double(corrected) * row.activation_scales[group] *
                      row.weight_scales[index];
      if (row.minimums != nullptr) {
        scaled +=
            double(row.minimums[group]) * weight_sum * row.weight_scales[index];
      }
      accumulated += scaled;
    }
    row.result[output] = accumulated;
  }
}

inline void project_w4_row(const RowProjection &row, int activation_bits) {
  if (activation_bits == 4) {
    if (row.zero_points != nullptr) {
      project_row<true, true>(row);
    } else {
      project_row<true, false>(row);
    }
  } else if (row.zero_points != nullptr) {
    project_row<false, true>(row);
  } else {
    project_row<false, false>(row);
  }
}

}  // namespace quik::cpu

#endif
