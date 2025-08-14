#ifndef QUIK_CPU_SPARSE_ROW_H
#define QUIK_CPU_SPARSE_ROW_H

#include <array>
#include <cstring>

#include "_cpu_packed_row.h"

namespace quik::cpu {

inline constexpr std::array<std::uint8_t, 16> ValidQuartetMasks{
    0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0,
};
inline constexpr std::array<std::uint8_t, 16> FirstRetainedLane{
    0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 2, 0, 0, 0,
};
inline constexpr std::array<std::uint8_t, 16> SecondRetainedLane{
    0, 0, 0, 1, 0, 2, 2, 0, 0, 3, 3, 0, 3, 0, 0, 0,
};

inline bool valid_mask_pairs(const std::uint8_t *masks, std::size_t count) {
  std::size_t position = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
  const auto table = vld1q_u8(ValidQuartetMasks.data());
  const auto nibble = vdupq_n_u8(15);
  for (; count - position >= 16; position += 16) {
    const auto bytes = vld1q_u8(masks + position);
    const auto low = vqtbl1q_u8(table, vandq_u8(bytes, nibble));
    const auto high = vqtbl1q_u8(table, vshrq_n_u8(bytes, 4));
    if (vminvq_u8(vandq_u8(low, high)) == 0) {
      return false;
    }
  }
#endif
  for (; position < count; ++position) {
    if (!ValidQuartetMasks[masks[position] & 15] ||
        !ValidQuartetMasks[masks[position] >> 4]) {
      return false;
    }
  }
  return true;
}

inline bool valid_sparse_masks(const std::uint8_t *masks,
                               std::size_t row_groups, int quartets) {
  const auto mask_width = std::size_t((quartets + 1) / 2);
  if (quartets % 2 == 0) {
    return valid_mask_pairs(masks, row_groups * mask_width);
  }
  for (std::size_t group = 0; group < row_groups; ++group) {
    const auto *data = masks + group * mask_width;
    const auto tail = data[mask_width - 1];
    if (tail >> 4 || !ValidQuartetMasks[tail & 15] ||
        !valid_mask_pairs(data, mask_width - 1)) {
      return false;
    }
  }
  return true;
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
template <bool PackedActivation>
inline int8x16x4_t activation_lanes(const std::uint8_t *activations,
                                    int quartet) {
  if constexpr (PackedActivation) {
    const auto first = load_pairs<true>(activations, 2 * quartet);
    const auto second = load_pairs<true>(activations, 2 * quartet + 16);
    return {{vzip1q_s8(first.val[0], first.val[1]),
             vzip2q_s8(first.val[0], first.val[1]),
             vzip1q_s8(second.val[0], second.val[1]),
             vzip2q_s8(second.val[0], second.val[1])}};
  }
  const auto *codes =
      reinterpret_cast<const std::int8_t *>(activations) + 4 * quartet;
  return {{vld1q_s8(codes), vld1q_s8(codes + 16), vld1q_s8(codes + 32),
           vld1q_s8(codes + 48)}};
}

template <bool PackedActivation>
inline int8x16x2_t activation_half_lanes(const std::uint8_t *activations,
                                         int quartet) {
  if constexpr (PackedActivation) {
    const auto block = load_pairs<true>(activations, 2 * quartet);
    return {{vzip1q_s8(block.val[0], block.val[1]),
             vzip2q_s8(block.val[0], block.val[1])}};
  }
  const auto *codes =
      reinterpret_cast<const std::int8_t *>(activations) + 4 * quartet;
  return {{vld1q_s8(codes), vld1q_s8(codes + 16)}};
}

template <bool PackedWeight>
inline int8x8x2_t load_half_weight_pairs(const std::uint8_t *weights,
                                         int quartet) {
  if constexpr (PackedWeight) {
    const auto bytes = vld1_u8(weights + quartet);
    const auto low = vreinterpret_s8_u8(vshl_n_u8(bytes, 4));
    return {{vshr_n_s8(low, 4), vshr_n_s8(vreinterpret_s8_u8(bytes), 4)}};
  }
  return vld2_s8(reinterpret_cast<const std::int8_t *>(weights) + 2 * quartet);
}
#endif

template <bool PackedWeight, bool PackedActivation, bool WeightSum,
          bool ShortTail, std::size_t Rows>
inline void sparse_row_products(const std::uint8_t *weights,
                                const std::uint8_t *const (&activations)[Rows],
                                const std::uint8_t *masks, int width,
                                std::int32_t (&dots)[Rows],
                                std::int32_t &weight_sum) {
  const auto full_quartets = width / 4;
  int quartet = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
  constexpr std::array<std::uint8_t, 16> quartet_bases{
      0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60,
  };
  const auto bases = vld1q_u8(quartet_bases.data());
  const auto first_table = vld1q_u8(FirstRetainedLane.data());
  const auto second_table = vld1q_u8(SecondRetainedLane.data());
  const auto nibble = vdup_n_u8(15);
  int32x4_t products[Rows]{};
  for (; quartet + 16 <= full_quartets; quartet += 16) {
    const auto bytes = vld1_u8(masks + quartet / 2);
    const auto interleaved =
        vzip_u8(vand_u8(bytes, nibble), vshr_n_u8(bytes, 4));
    const auto selections = vcombine_u8(interleaved.val[0], interleaved.val[1]);
    const auto weight = load_pairs<PackedWeight>(weights, quartet);
    const auto first_indices =
        vaddq_u8(bases, vqtbl1q_u8(first_table, selections));
    const auto second_indices =
        vaddq_u8(bases, vqtbl1q_u8(second_table, selections));
    for (std::size_t row = 0; row < Rows; ++row) {
      const auto activation =
          activation_lanes<PackedActivation>(activations[row], quartet);
      products[row] = vdotq_s32(products[row], weight.val[0],
                                vqtbl4q_s8(activation, first_indices));
      products[row] = vdotq_s32(products[row], weight.val[1],
                                vqtbl4q_s8(activation, second_indices));
    }
    if constexpr (WeightSum) {
      weight_sum +=
          int(vaddlvq_s8(weight.val[0])) + int(vaddlvq_s8(weight.val[1]));
    }
  }
  // At most 65,536 retained weights contribute to one sparse group.
  for (std::size_t row = 0; row < Rows; ++row) {
    dots[row] += vaddvq_s32(products[row]);
  }
#endif
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
  if (ShortTail && quartet + 8 <= full_quartets) {
    std::uint8_t mask_bytes[8]{};
    std::memcpy(mask_bytes, masks + quartet / 2, 4);
    const auto bytes = vld1_u8(mask_bytes);
    const auto selections =
        vzip_u8(vand_u8(bytes, nibble), vshr_n_u8(bytes, 4)).val[0];
    const auto weight = load_half_weight_pairs<PackedWeight>(weights, quartet);
    const auto base = vget_low_u8(bases);
    const auto first_indices =
        vadd_u8(base, vqtbl1_u8(first_table, selections));
    const auto second_indices =
        vadd_u8(base, vqtbl1_u8(second_table, selections));
    for (std::size_t row = 0; row < Rows; ++row) {
      const auto activation =
          activation_half_lanes<PackedActivation>(activations[row], quartet);
      auto partial = vdup_n_s32(0);
      partial = vdot_s32(partial, weight.val[0],
                         vqtbl2_s8(activation, first_indices));
      partial = vdot_s32(partial, weight.val[1],
                         vqtbl2_s8(activation, second_indices));
      dots[row] += vaddv_s32(partial);
    }
    if constexpr (WeightSum) {
      weight_sum +=
          int(vaddlv_s8(weight.val[0])) + int(vaddlv_s8(weight.val[1]));
    }
    quartet += 8;
  }
#endif
  for (; quartet < full_quartets; ++quartet) {
    const auto selection = (masks[quartet / 2] >> (4 * (quartet % 2))) & 15;
    const auto first = signed_lane<PackedWeight>(weights, 2 * quartet);
    const auto second = signed_lane<PackedWeight>(weights, 2 * quartet + 1);
    for (std::size_t row = 0; row < Rows; ++row) {
      dots[row] += first * signed_lane<PackedActivation>(
                               activations[row],
                               4 * quartet + FirstRetainedLane[selection]) +
                   second * signed_lane<PackedActivation>(
                                activations[row],
                                4 * quartet + SecondRetainedLane[selection]);
    }
    if constexpr (WeightSum) {
      weight_sum += first + second;
    }
  }
  const auto remaining = width % 4;
  if (remaining) {
    const auto selection = (masks[quartet / 2] >> (4 * (quartet % 2))) & 15;
    const std::array<int, 2> retained{FirstRetainedLane[selection],
                                      SecondRetainedLane[selection]};
    for (int slot = 0; slot < 2; ++slot) {
      if (retained[slot] < remaining) {
        const auto weight =
            signed_lane<PackedWeight>(weights, 2 * quartet + slot);
        for (std::size_t row = 0; row < Rows; ++row) {
          dots[row] +=
              weight * signed_lane<PackedActivation>(
                           activations[row], 4 * quartet + retained[slot]);
        }
        if constexpr (WeightSum) {
          weight_sum += weight;
        }
      }
    }
  }
}

template <bool PackedWeight, bool PackedActivation, bool WeightSum,
          std::size_t Rows, bool ShortTail>
inline void project_sparse(const RowProjection &row,
                           const std::uint8_t *masks) {
  const auto width = std::size_t(row.width);
  const auto quartets = (width + 3) / 4;
  const auto mask_stride = (quartets + 1) / 2;
  const auto weight_stride = quartets * (PackedWeight ? 1 : 2);
  const auto activation_stride = PackedActivation ? (width + 1) / 2 : width;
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
      std::int32_t dots[Rows]{};
      std::int32_t weight_sum = 0;
      sparse_row_products<PackedWeight, PackedActivation, WeightSum, ShortTail>(
          row.weights + index * weight_stride, activations,
          masks + index * mask_stride, lanes, dots, weight_sum);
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

template <bool PackedWeight, std::size_t Rows, bool ShortTail>
inline void project_sparse_rows(const RowProjection &row,
                                const std::uint8_t *masks,
                                int activation_bits) {
  if (activation_bits == 4) {
    if (row.zero_points != nullptr) {
      project_sparse<PackedWeight, true, true, Rows, ShortTail>(row, masks);
    } else {
      project_sparse<PackedWeight, true, false, Rows, ShortTail>(row, masks);
    }
  } else if (row.zero_points != nullptr) {
    project_sparse<PackedWeight, false, true, Rows, ShortTail>(row, masks);
  } else {
    project_sparse<PackedWeight, false, false, Rows, ShortTail>(row, masks);
  }
}

template <bool PackedWeight, std::size_t Rows = 1>
inline void project_sparse_row(const RowProjection &row,
                               const std::uint8_t *masks, int activation_bits) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
  const auto width = std::size_t(row.width);
  const auto last = row.inputs - (row.groups - 1) * width;
  if ((row.groups > 1 && width % 64 >= 32) || last % 64 >= 32) {
    project_sparse_rows<PackedWeight, Rows, true>(row, masks, activation_bits);
    return;
  }
#endif
  project_sparse_rows<PackedWeight, Rows, false>(row, masks, activation_bits);
}

}  // namespace quik::cpu

#endif
