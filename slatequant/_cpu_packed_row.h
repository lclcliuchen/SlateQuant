#ifndef SLATEQUANT_CPU_PACKED_ROW_H
#define SLATEQUANT_CPU_PACKED_ROW_H

#include <algorithm>
#include <cstddef>
#include <cstdint>

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#endif

namespace slatequant::cpu {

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
  float *result32;
};

inline void store_result(const RowProjection &row, std::size_t index,
                         double value) {
  if (row.result32 != nullptr) {
    row.result32[index] = static_cast<float>(value);
  } else {
    row.result[index] = value;
  }
}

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

template <bool Packed, bool SplitBytes = true>
inline int8x8x2_t load_eight_pairs(const std::uint8_t *data, int pair) {
  if constexpr (Packed) {
    const auto bytes = vld1_u8(data + pair);
    const auto low = vreinterpret_s8_u8(vshl_n_u8(bytes, 4));
    const auto high = vreinterpret_s8_u8(bytes);
    return {{vshr_n_s8(low, 4), vshr_n_s8(high, 4)}};
  } else {
    const auto *lanes = reinterpret_cast<const std::int8_t *>(data) + 2 * pair;
    if constexpr (SplitBytes) {
      return vld2_s8(lanes);
    }
    return {{vld1_s8(lanes), vld1_s8(lanes + 8)}};
  }
}
#endif

template <bool PackedWeight, bool PackedActivation, bool WeightSum,
          bool ShortTile, std::size_t Rows>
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
  if (ShortTile && pair + 8 <= pairs) {
    const auto weight =
        load_eight_pairs<PackedWeight, split_bytes>(weights, pair);
    for (std::size_t r = 0; r < Rows; ++r) {
      const auto activation =
          load_eight_pairs<PackedActivation, split_bytes>(activations[r], pair);
      auto part = vdot_s32(vdup_n_s32(0), weight.val[0], activation.val[0]);
      part = vdot_s32(part, weight.val[1], activation.val[1]);
      dots[r] += vaddv_s32(part);
    }
    if constexpr (WeightSum) {
      weight_sum +=
          int(vaddlv_s8(weight.val[0])) + int(vaddlv_s8(weight.val[1]));
    }
    pair += 8;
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
          std::size_t Rows, bool ShortTile>
inline void project_rows(const RowProjection &row,
                         std::size_t output_start = 0) {
  const auto packed_width = std::size_t((row.width + 1) / 2);
  const auto width = std::size_t(row.width);
  const auto activation_stride = PackedActivation ? packed_width : width;
  const auto weight_stride = PackedWeight ? packed_width : width;
  for (std::size_t output = output_start; output < row.outputs; ++output) {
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
      row_products<PackedWeight, PackedActivation, WeightSum, ShortTile>(
          row.weights + index * weight_stride, activations, lanes, dots,
          weight_sum);
      for (std::size_t r = 0; r < Rows; ++r) {
        accumulated[r] += scale_group<WeightSum>(
            row, index, r * row.groups + group, dots[r], weight_sum);
      }
    }
    for (std::size_t r = 0; r < Rows; ++r) {
      store_result(row, r * row.outputs + output, accumulated[r]);
    }
  }
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
template <bool PackedWeight, bool PackedActivation, std::size_t Rows,
          bool WeightSum, bool Tail>
inline void project_dense_columns(const RowProjection &row) {
  constexpr std::size_t columns = 4;
  const auto width = std::size_t(row.width);
  const auto packed_bytes = (width + std::size_t(Tail)) / 2;
  const auto activation_bytes = PackedActivation ? packed_bytes : width;
  const auto weight_bytes = PackedWeight ? packed_bytes : width;
  const auto column_stride = row.groups * weight_bytes;
  const auto tiled_outputs = row.outputs - row.outputs % columns;
  constexpr bool split_bytes = PackedWeight || PackedActivation;
  for (std::size_t output = 0; output < tiled_outputs; output += columns) {
    double accumulated[Rows][columns]{};
    for (std::size_t group = 0; group < row.groups; ++group) {
      const auto features = std::min(width, row.inputs - group * width);
      const auto index = output * row.groups + group;
      const auto *tile_weights = row.weights + index * weight_bytes;
      int32x4_t dots[Rows][columns]{};
      std::int32_t weight_sums[columns]{};
      const auto vector_pairs =
          Tail ? int(features / 32) * 16 : int(features / 2);
      for (int pair = 0; pair < vector_pairs; pair += 16) {
        int8x16x2_t lanes[Rows];
        for (std::size_t r = 0; r < Rows; ++r) {
          lanes[r] = load_pairs<PackedActivation, split_bytes>(
              row.activations + (r * row.groups + group) * activation_bytes,
              pair);
        }
        for (std::size_t c = 0; c < columns; ++c) {
          const auto weight = load_pairs<PackedWeight, split_bytes>(
              tile_weights + c * column_stride, pair);
          if constexpr (WeightSum) {
            if constexpr (PackedWeight) {
              weight_sums[c] +=
                  int(vaddlvq_s8(vaddq_s8(weight.val[0], weight.val[1])));
            } else {
              // W8 pairs can overflow an int8 sum before widening.
              weight_sums[c] += int(vaddlvq_s8(weight.val[0])) +
                                int(vaddlvq_s8(weight.val[1]));
            }
          }
          for (std::size_t r = 0; r < Rows; ++r) {
            const auto first =
                vdotq_s32(dots[r][c], weight.val[0], lanes[r].val[0]);
            dots[r][c] = vdotq_s32(first, weight.val[1], lanes[r].val[1]);
          }
        }
      }
      std::int64_t tail_dots[Rows][columns]{};
      if constexpr (Tail) {
        const auto live = int(features) - 2 * vector_pairs;
        if (live > 0) {
          const auto activation_offset =
              PackedActivation ? vector_pairs : 2 * vector_pairs;
          const std::uint8_t *tail_activations[Rows];
          for (std::size_t r = 0; r < Rows; ++r) {
            tail_activations[r] = row.activations +
                                  (r * row.groups + group) * activation_bytes +
                                  activation_offset;
          }
          const auto weight_offset =
              PackedWeight ? vector_pairs : 2 * vector_pairs;
          for (std::size_t c = 0; c < columns; ++c) {
            std::int64_t suffix[Rows]{};
            row_products<PackedWeight, PackedActivation, WeightSum, true>(
                tile_weights + c * column_stride + weight_offset,
                tail_activations, live, suffix, weight_sums[c]);
            for (std::size_t r = 0; r < Rows; ++r) {
              tail_dots[r][c] = suffix[r];
            }
          }
        }
      }
      for (std::size_t r = 0; r < Rows; ++r) {
        for (std::size_t c = 0; c < columns; ++c) {
          accumulated[r][c] += scale_group<WeightSum>(
              row, index + c * row.groups, r * row.groups + group,
              vaddlvq_s32(dots[r][c]) + tail_dots[r][c], weight_sums[c]);
        }
      }
    }
    for (std::size_t r = 0; r < Rows; ++r) {
      for (std::size_t c = 0; c < columns; ++c) {
        store_result(row, r * row.outputs + output + c, accumulated[r][c]);
      }
    }
  }
  project_rows<PackedWeight, PackedActivation, WeightSum, Rows, Tail>(
      row, tiled_outputs);
}

template <bool PackedWeight, bool PackedActivation, std::size_t Rows>
inline void dispatch_dense_columns(const RowProjection &row, bool tail) {
  if (tail) {
    if (row.zero_points != nullptr) {
      project_dense_columns<PackedWeight, PackedActivation, Rows, true, true>(
          row);
    } else {
      project_dense_columns<PackedWeight, PackedActivation, Rows, false, true>(
          row);
    }
  } else if (row.zero_points != nullptr) {
    project_dense_columns<PackedWeight, PackedActivation, Rows, true, false>(
        row);
  } else {
    project_dense_columns<PackedWeight, PackedActivation, Rows, false, false>(
        row);
  }
}
#endif

template <bool PackedWeight, std::size_t Rows, bool ShortTile>
inline void project_dense_rows(const RowProjection &row, int activation_bits) {
  if (activation_bits == 4) {
    if (row.zero_points != nullptr) {
      project_rows<PackedWeight, true, true, Rows, ShortTile>(row);
    } else {
      project_rows<PackedWeight, true, false, Rows, ShortTile>(row);
    }
  } else if (row.zero_points != nullptr) {
    project_rows<PackedWeight, false, true, Rows, ShortTile>(row);
  } else {
    project_rows<PackedWeight, false, false, Rows, ShortTile>(row);
  }
}

template <bool PackedWeight, std::size_t Rows = 1>
inline void project_dense_row(const RowProjection &row, int activation_bits) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
  const auto width = std::size_t(row.width);
  const auto last = row.inputs - (row.groups - 1) * width;
  if (row.outputs >= 32 && width >= 32) {
    const bool tail = width % 32 != 0 || last % 32 != 0;
    if (activation_bits == 4 && (PackedWeight || width % 16 == 0)) {
      dispatch_dense_columns<PackedWeight, true, Rows>(row, tail);
      return;
    }
    if (activation_bits == 8 && width % 32 == 0) {
      dispatch_dense_columns<PackedWeight, false, Rows>(row, tail);
      return;
    }
  }
  if ((row.groups > 1 && width % 32 >= 16) || last % 32 >= 16) {
    project_dense_rows<PackedWeight, Rows, true>(row, activation_bits);
    return;
  }
#endif
  project_dense_rows<PackedWeight, Rows, false>(row, activation_bits);
}

}  // namespace slatequant::cpu

#endif
