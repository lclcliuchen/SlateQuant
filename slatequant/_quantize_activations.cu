// CUDA-side reduction, quantization, and packing for validated FP32 rows.

namespace {

constexpr unsigned int kWarpMask = 0xffffffffu;
constexpr float kMinimumScale = 1.1754943508222875e-38f;
constexpr float kMinOffsetStep = 1.0e-6f;
constexpr float kFloatMax = 3.4028234663852886e38f;

struct ActivationGroups {
  const float* rows;
  unsigned char* codes;
  float* scales;
  int* zero_points;
  long long row_count;
  long long inputs;
  long long groups;
  long long row_stride;
  long long input_stride;
  int width;
  int bits;
};

struct MinOffsetGroups {
  ActivationGroups packed;
  const bool* included;
  float* minimums;
  int* invalid;
};

__device__ __forceinline__ int clamp_code(int value, int lower, int upper) {
  return value < lower ? lower : (value > upper ? upper : value);
}

template <bool affine>
__device__ __forceinline__ int quantized_code(float value, float scale,
                                              int zero_point, int shift) {
  if (affine) {
    const int rounded = __double2int_rn(__ddiv_rn(value, scale));
    return clamp_code(rounded + zero_point, -shift, shift - 1);
  }
  const int rounded = __float2int_rn(__fdiv_rn(value, scale));
  return clamp_code(rounded, 1 - shift, shift - 1);
}

template <bool affine>
__device__ __forceinline__ void quantize(const ActivationGroups& groups) {
  const int lane = threadIdx.x % warpSize;
  const int warps = blockDim.x / warpSize;
  const long long start =
      static_cast<long long>(blockIdx.x) * warps + threadIdx.x / warpSize;
  const long long stride = static_cast<long long>(gridDim.x) * warps;
  const int shift = 1 << (groups.bits - 1);
  const int bytes = groups.bits == 4 ? (groups.width + 1) / 2 : groups.width;

  for (long long tile = start; tile < groups.row_count * groups.groups;
       tile += stride) {
    const long long row = tile / groups.groups;
    const long long column = (tile % groups.groups) * groups.width;
    const long long remaining = groups.inputs - column;
    const int live = remaining < groups.width ? remaining : groups.width;
    const float* input =
        groups.rows + row * groups.row_stride + column * groups.input_stride;
    float lower = 0.0f;
    float upper = 0.0f;
    for (int k = lane; k < live; k += warpSize) {
      const float value = input[k * groups.input_stride];
      const float candidate = affine || value >= 0.0f ? value : -value;
      upper = candidate > upper ? candidate : upper;
      if (affine) {
        lower = value < lower ? value : lower;
      }
    }
    for (int distance = warpSize / 2; distance != 0; distance /= 2) {
      const float high = __shfl_down_sync(kWarpMask, upper, distance);
      upper = high > upper ? high : upper;
      if (affine) {
        const float low = __shfl_down_sync(kWarpMask, lower, distance);
        lower = low < lower ? low : lower;
      }
    }

    float scale = 1.0f;
    int zero_point = 0;
    if (lane == 0) {
      // PyTorch CUDA divides by these CPU scalars via a reciprocal multiply.
      // Keep that rounding before rounding individual activation codes.
      if (affine) {
        const double range = static_cast<double>(upper) - lower;
        if (range != 0.0) {
          const double reciprocal = groups.bits == 4 ? 1.0 / 15.0 : 1.0 / 255.0;
          const double step = range * reciprocal;
          scale =
              static_cast<float>(step < kMinimumScale ? kMinimumScale : step);
          const int zero = __double2int_rn(__ddiv_rn(-lower, scale));
          zero_point = clamp_code(zero, 0, 2 * shift - 1) - shift;
        }
        groups.zero_points[tile] = zero_point;
      } else if (upper != 0.0f) {
        const float reciprocal = groups.bits == 4 ? 1.0f / 7.0f : 1.0f / 127.0f;
        const float step = upper * reciprocal;
        scale = step < kMinimumScale ? kMinimumScale : step;
      }
      groups.scales[tile] = scale;
    }
    scale = __shfl_sync(kWarpMask, scale, 0);
    if (affine) {
      zero_point = __shfl_sync(kWarpMask, zero_point, 0);
    }

    unsigned char* packed = groups.codes + tile * bytes;
    const int codes_per_byte = groups.bits == 4 ? 2 : 1;
    for (int i = lane; i < bytes; i += warpSize) {
      const int k = i * codes_per_byte;
      const int first =
          k < live ? quantized_code<affine>(input[k * groups.input_stride],
                                            scale, zero_point, shift)
                   : zero_point;
      if (codes_per_byte == 1) {
        packed[i] = static_cast<unsigned char>(first);
      } else {
        // Logical padding quantizes like zero. The unused high nibble stays
        // zero.
        int second = 0;
        if (k + 1 < groups.width) {
          second = k + 1 < live ? quantized_code<affine>(
                                      input[(k + 1) * groups.input_stride],
                                      scale, zero_point, shift)
                                : zero_point;
        }
        packed[i] =
            static_cast<unsigned char>((first & 15) | ((second & 15) << 4));
      }
    }
  }
}

__device__ __forceinline__ float round_fp16(float value) {
  unsigned short narrowed;
  float widened;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(narrowed) : "f"(value));
  asm("cvt.f32.f16 %0, %1;" : "=f"(widened) : "h"(narrowed));
  return widened;
}

template <bool bfloat16>
__device__ __forceinline__ float round_metadata(float value) {
  if (bfloat16) {
    // RNE in the FP32 register representation also works before SM80.
    unsigned int word = __float_as_uint(value);
    if ((word & 0x7f800000u) == 0x7f800000u) {
      return value;
    }
    word += 0x7fffu + ((word >> 16) & 1u);
    return __uint_as_float(word & 0xffff0000u);
  }
  return round_fp16(value);
}

__device__ __forceinline__ bool finite(float value) {
  return value >= -kFloatMax && value <= kFloatMax;
}

template <bool bfloat16>
__device__ __forceinline__ int min_offset_code(
    const float* input, const bool* included, long long stride, int k, int live,
    float minimum, float scale, int shift, bool& invalid) {
  if (k >= live || (included && !included[k])) {
    return -shift;
  }
  const float source = round_metadata<bfloat16>(input[k * stride]);
  const float difference = round_metadata<bfloat16>(source - minimum);
  const float quotient = round_metadata<bfloat16>(__fdiv_rn(difference, scale));
  if (!finite(quotient)) {
    invalid = true;
    return -shift;
  }
  // Bound before converting large intermediate values to int32.
  const int limit = 2 * shift - 1;
  const float bounded =
      quotient < 0.0f
          ? 0.0f
          : (quotient > limit ? static_cast<float>(limit) : quotient);
  return __float2int_rn(bounded) - shift;
}

template <bool bfloat16>
__device__ __forceinline__ void quantize_min_offset(
    const MinOffsetGroups& args) {
  const ActivationGroups& groups = args.packed;
  const int lane = threadIdx.x % warpSize;
  const int warps = blockDim.x / warpSize;
  const long long start =
      static_cast<long long>(blockIdx.x) * warps + threadIdx.x / warpSize;
  const long long stride = static_cast<long long>(gridDim.x) * warps;
  const int shift = 1 << (groups.bits - 1);
  const int codes_per_byte = 8 / groups.bits;
  const int bytes = (groups.width + codes_per_byte - 1) / codes_per_byte;
  const float reciprocal = groups.bits == 4 ? 1.0f / 15.0f : 1.0f / 255.0f;

  for (long long tile = start; tile < groups.row_count * groups.groups;
       tile += stride) {
    const long long row = tile / groups.groups;
    const long long column = (tile % groups.groups) * groups.width;
    const long long remaining = groups.inputs - column;
    const int live = remaining < groups.width ? remaining : groups.width;
    const float* input =
        groups.rows + row * groups.row_stride + column * groups.input_stride;
    const bool* included = args.included ? args.included + column : nullptr;
    float lower = kFloatMax;
    float upper = -kFloatMax;
    bool invalid = false;
    for (int k = lane; k < live; k += warpSize) {
      if (included && !included[k]) {
        continue;
      }
      const float value =
          round_metadata<bfloat16>(input[k * groups.input_stride]);
      if (!finite(value)) {
        invalid = true;
        continue;
      }
      lower = value < lower ? value : lower;
      upper = value > upper ? value : upper;
    }
    for (int distance = warpSize / 2; distance != 0; distance /= 2) {
      const float low = __shfl_down_sync(kWarpMask, lower, distance);
      const float high = __shfl_down_sync(kWarpMask, upper, distance);
      lower = low < lower ? low : lower;
      upper = high > upper ? high : upper;
    }

    float scale = 0.0f;
    if (lane == 0) {
      if (upper < lower) {
        lower = upper = 0.0f;
      }
      // Match the FP32 scalar reciprocal multiply before rounding metadata.
      const float step = (upper - lower) * reciprocal;
      scale = round_metadata<bfloat16>(step < kMinOffsetStep ? kMinOffsetStep
                                                             : step);
      invalid |= !finite(scale);
      groups.scales[tile] = scale;
      groups.zero_points[tile] = -shift;
      args.minimums[tile] = lower;
    }
    const float minimum = __shfl_sync(kWarpMask, lower, 0);
    scale = __shfl_sync(kWarpMask, scale, 0);

    unsigned char* packed = groups.codes + tile * bytes;
    for (int i = lane; i < bytes; i += warpSize) {
      const int k = i * codes_per_byte;
      const int first =
          min_offset_code<bfloat16>(input, included, groups.input_stride, k,
                                    live, minimum, scale, shift, invalid);
      if (codes_per_byte == 1) {
        packed[i] = static_cast<unsigned char>(first);
      } else {
        const int second =
            k + 1 < groups.width
                ? min_offset_code<bfloat16>(input, included,
                                            groups.input_stride, k + 1, live,
                                            minimum, scale, shift, invalid)
                : 0;
        packed[i] =
            static_cast<unsigned char>((first & 15) | ((second & 15) << 4));
      }
    }
    if (invalid) {
      atomicExch(args.invalid, 1);
    }
  }
}

}  // namespace

extern "C" __global__ void slatequant_quantize_symmetric(
    const float* rows, unsigned char* codes, float* scales, int* zero_points,
    long long row_count, long long inputs, long long groups,
    long long row_stride, long long input_stride, int width, int bits) {
  quantize<false>({rows, codes, scales, zero_points, row_count, inputs, groups,
                   row_stride, input_stride, width, bits});
}

extern "C" __global__ void slatequant_quantize_affine(
    const float* rows, unsigned char* codes, float* scales, int* zero_points,
    long long row_count, long long inputs, long long groups,
    long long row_stride, long long input_stride, int width, int bits) {
  quantize<true>({rows, codes, scales, zero_points, row_count, inputs, groups,
                  row_stride, input_stride, width, bits});
}

extern "C" __global__ void slatequant_quantize_min_offset(
    const float* rows, unsigned char* codes, float* scales, int* zero_points,
    const bool* included, float* minimums, int* invalid, long long row_count,
    long long inputs, long long groups, long long row_stride,
    long long input_stride, int width, int bits, int bfloat16) {
  const MinOffsetGroups args{
      {rows, codes, scales, zero_points, row_count, inputs, groups, row_stride,
       input_stride, width, bits},
      included,
      minimums,
      invalid};
  if (bfloat16) {
    quantize_min_offset<true>(args);
  } else {
    quantize_min_offset<false>(args);
  }
}
