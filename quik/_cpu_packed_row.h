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

template <bool PackedWeight, bool PackedActivation, bool WeightSum,
          std::size_t Rows>
inline void row_products(const std::uint8_t *weights,
                         const std::uint8_t *const (&activations)[Rows],
                         int width, std::int64_t (&dots)[Rows],
                         std::int32_t &weight_sum) {
  const auto pairs = width / 2;
  int pair = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
  // Matching byte layouts already align corresponding dot-product lanes.
  constexpr bool split_bytes = PackedWeight || PackedActivation;
  int32x4_t products[Rows]{};
  for (; pair + 16 <= pairs; pair += 16) {
    const auto weight = load_pairs<PackedWeight, split_bytes>(weights, pair);
    for (std::size_t row = 0; row < Rows; ++row) {
      const auto activation =
          load_pairs<PackedActivation, split_bytes>(activations[row], pair);
      products[row] =
          vdotq_s32(products[row], weight.val[0], activation.val[0]);
      products[row] =
          vdotq_s32(products[row], weight.val[1], activation.val[1]);
    }
    if constexpr (WeightSum) {
      weight_sum +=
          int(vaddlvq_s8(weight.val[0])) + int(vaddlvq_s8(weight.val[1]));
    }
  }
  // Each lane holds at most 32,768 products. Their horizontal sum may exceed
  // INT32.
  for (std::size_t row = 0; row < Rows; ++row) {
    dots[row] += vaddlvq_s32(products[row]);
  }
#endif
  for (; pair < pairs; ++pair) {
    const auto low_weight = signed_lane<PackedWeight>(weights, 2 * pair);
    const auto high_weight = signed_lane<PackedWeight>(weights, 2 * pair + 1);
    for (std::size_t row = 0; row < Rows; ++row) {
      const auto low_activation =
          signed_lane<PackedActivation>(activations[row], 2 * pair);
      const auto high_activation =
          signed_lane<PackedActivation>(activations[row], 2 * pair + 1);
      dots[row] += low_weight * low_activation + high_weight * high_activation;
    }
    if constexpr (WeightSum) {
      weight_sum += low_weight + high_weight;
    }
  }
  if (width % 2) {
    const auto weight = signed_lane<PackedWeight>(weights, 2 * pairs);
    for (std::size_t row = 0; row < Rows; ++row) {
      const auto activation =
          signed_lane<PackedActivation>(activations[row], 2 * pairs);
      dots[row] += weight * activation;
    }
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

template <bool PackedWeight, bool PackedActivation, bool WeightSum,
          std::size_t Rows = 1>
inline void project_rows(const RowProjection &row) {
  const auto packed_width = std::size_t((row.width + 1) / 2);
  const auto width = std::size_t(row.width);
  const auto activation_stride = PackedActivation ? packed_width : width;
  const auto weight_stride = PackedWeight ? packed_width : width;
  for (std::size_t output = 0; output < row.outputs; ++output) {
    double accumulated[Rows]{};
    for (std::size_t group = 0; group < row.groups; ++group) {
      const auto index = output * row.groups + group;
      const auto lanes = int(std::min(width, row.inputs - group * width));
      const std::uint8_t *activations[Rows];
      for (std::size_t r = 0; r < Rows; ++r) {
        activations[r] =
            row.activations + (r * row.groups + group) * activation_stride;
      }
      std::int64_t dots[Rows]{};
      std::int32_t weight_sum = 0;
      row_products<PackedWeight, PackedActivation, WeightSum>(
          row.weights + index * weight_stride, activations, lanes, dots,
          weight_sum);
      for (std::size_t r = 0; r < Rows; ++r) {
        accumulated[r] += scale_group<WeightSum>(
            row, index, r * row.groups + group, dots[r], weight_sum);
      }
    }
    for (std::size_t r = 0; r < Rows; ++r) {
      row.result[r * row.outputs + output] = accumulated[r];
    }
  }
}

template <bool PackedWeight>
inline void project_dense_row(const RowProjection &row, int activation_bits) {
  if (activation_bits == 4) {
    if (row.zero_points != nullptr) {
      project_rows<PackedWeight, true, true>(row);
    } else {
      project_rows<PackedWeight, true, false>(row);
    }
  } else if (row.zero_points != nullptr) {
    project_rows<PackedWeight, false, true>(row);
  } else {
    project_rows<PackedWeight, false, false>(row);
  }
}

inline void project_dense_byte_pair(const RowProjection &row) {
  if (row.zero_points != nullptr) {
    project_rows<false, false, true, 2>(row);
  } else {
    project_rows<false, false, false, 2>(row);
  }
}

}  // namespace quik::cpu

#endif
