#ifndef QUIK_CPU_PACKED_ROW_H
#define QUIK_CPU_PACKED_ROW_H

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

template <bool Packed>
inline int signed_lane(const std::uint8_t *data, int lane) {
  if constexpr (Packed) {
    return (((data[lane / 2] >> ((lane % 2) * 4)) & 15) ^ 8) - 8;
  }
  return reinterpret_cast<const std::int8_t *>(data)[lane];
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
template <bool Packed, bool SplitBytes = true>
inline int8x16x2_t load_pairs(const std::uint8_t *data, int pair) {
  if constexpr (Packed) {
    const auto bytes = vld1q_u8(data + pair);
    const auto low = vreinterpretq_s8_u8(vshlq_n_u8(bytes, 4));
    const auto high = vreinterpretq_s8_u8(bytes);
    return {{vshrq_n_s8(low, 4), vshrq_n_s8(high, 4)}};
  } else {
    const auto *lanes = reinterpret_cast<const std::int8_t *>(data) + 2 * pair;
    if constexpr (SplitBytes) {
      return vld2q_s8(lanes);
    }
    return {{vld1q_s8(lanes), vld1q_s8(lanes + 16)}};
  }
}
#endif

template <bool PackedWeight, bool PackedActivation, bool WeightSum>
inline void row_products(const std::uint8_t *weights,
                         const std::uint8_t *activations, int width,
                         std::int64_t &dot, std::int32_t &weight_sum) {
  const auto pairs = width / 2;
  int pair = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
  // Matching byte layouts already align corresponding dot-product lanes.
  constexpr bool split_bytes = PackedWeight || PackedActivation;
  int32x4_t products = vdupq_n_s32(0);
  for (; pair + 16 <= pairs; pair += 16) {
    const auto weight = load_pairs<PackedWeight, split_bytes>(weights, pair);
    const auto activation =
        load_pairs<PackedActivation, split_bytes>(activations, pair);
    products = vdotq_s32(products, weight.val[0], activation.val[0]);
    products = vdotq_s32(products, weight.val[1], activation.val[1]);
    if constexpr (WeightSum) {
      weight_sum +=
          int(vaddlvq_s8(weight.val[0])) + int(vaddlvq_s8(weight.val[1]));
    }
  }
  // Each lane holds at most 32,768 products. Their horizontal sum may exceed
  // INT32.
  dot += vaddlvq_s32(products);
#endif
  for (; pair < pairs; ++pair) {
    const auto low_weight = signed_lane<PackedWeight>(weights, 2 * pair);
    const auto high_weight = signed_lane<PackedWeight>(weights, 2 * pair + 1);
    const auto low_activation =
        signed_lane<PackedActivation>(activations, 2 * pair);
    const auto high_activation =
        signed_lane<PackedActivation>(activations, 2 * pair + 1);
    dot += low_weight * low_activation + high_weight * high_activation;
    if constexpr (WeightSum) {
      weight_sum += low_weight + high_weight;
    }
  }
  if (width % 2) {
    const auto weight = signed_lane<PackedWeight>(weights, 2 * pairs);
    const auto activation =
        signed_lane<PackedActivation>(activations, 2 * pairs);
    dot += weight * activation;
    if constexpr (WeightSum) {
      weight_sum += weight;
    }
  }
}

template <bool WeightSum>
inline double scale_group(const RowProjection &row, std::size_t index,
                          std::size_t group, std::int64_t dot,
                          std::int32_t weight_sum) {
  if constexpr (WeightSum) {
    dot -= std::int64_t(row.zero_points[group]) * weight_sum;
  }
  double scaled =
      double(dot) * row.activation_scales[group] * row.weight_scales[index];
  if (row.minimums != nullptr) {
    scaled +=
        double(row.minimums[group]) * weight_sum * row.weight_scales[index];
  }
  return scaled;
}

template <bool PackedWeight, bool PackedActivation, bool WeightSum>
inline void project_row(const RowProjection &row) {
  const auto packed_width = std::size_t((row.width + 1) / 2);
  const auto width = std::size_t(row.width);
  const auto activation_stride = PackedActivation ? packed_width : width;
  const auto weight_stride = PackedWeight ? packed_width : width;
  for (std::size_t output = 0; output < row.outputs; ++output) {
    double accumulated = 0.0;
    for (std::size_t group = 0; group < row.groups; ++group) {
      const auto index = output * row.groups + group;
      const auto lanes = int(std::min(width, row.inputs - group * width));
      std::int64_t dot = 0;
      std::int32_t weight_sum = 0;
      row_products<PackedWeight, PackedActivation, WeightSum>(
          row.weights + index * weight_stride,
          row.activations + group * activation_stride, lanes, dot, weight_sum);
      accumulated += scale_group<WeightSum>(row, index, group, dot, weight_sum);
    }
    row.result[output] = accumulated;
  }
}

template <bool PackedWeight>
inline void project_dense_row(const RowProjection &row, int activation_bits) {
  if (activation_bits == 4) {
    if (row.zero_points != nullptr) {
      project_row<PackedWeight, true, true>(row);
    } else {
      project_row<PackedWeight, true, false>(row);
    }
  } else if (row.zero_points != nullptr) {
    project_row<PackedWeight, false, true>(row);
  } else {
    project_row<PackedWeight, false, false>(row);
  }
}

}  // namespace quik::cpu

#endif
