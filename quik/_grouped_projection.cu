// INT8 activations by packed INT4 or INT8 weights. Each warp computes one output at a time.

namespace {

__device__ __forceinline__ unsigned int pack_bytes(const unsigned char* codes,
                                                    int first, int width) {
    unsigned int lanes = 0;
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
        if (first + lane < width) {
            lanes |= static_cast<unsigned int>(codes[first + lane]) << (8 * lane);
        }
    }
    return lanes;
}

__device__ __forceinline__ unsigned int unpack_nibbles(const unsigned char* codes,
                                                       int first, int width) {
    unsigned int lanes = 0;
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
        const int index = first + lane;
        if (index < width) {
            const int nibble = (codes[index / 2] >> (4 * (index % 2))) & 15;
            const int code = (nibble ^ 8) - 8;
            lanes |= (static_cast<unsigned int>(code) & 255) << (8 * lane);
        }
    }
    return lanes;
}

template <bool int4>
__device__ __forceinline__ int group_product(const unsigned char* activations,
                                              const unsigned char* weights, int width) {
    const int lane = threadIdx.x % warpSize;
    int dot = 0;
    for (int index = 4 * lane; index < width; index += 4 * warpSize) {
        const unsigned int input = pack_bytes(activations, index, width);
        const unsigned int weight = int4 ? unpack_nibbles(weights, index, width)
                                         : pack_bytes(weights, index, width);
        dot = __dp4a(static_cast<int>(input), static_cast<int>(weight), dot);
    }
    for (int distance = warpSize / 2; distance > 0; distance /= 2) {
        const int next = __shfl_down_sync(0xffffffffu, dot, distance);
        if (lane + distance < warpSize) {
            dot += next;
        }
    }
    return dot;
}

}  // namespace

extern "C" __global__ void quik_grouped_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, double* result,
    long long rows, long long outputs, long long groups, int width, int packed_width,
    int bits) {
    const int warps_per_block = blockDim.x / warpSize;
    const int lane = threadIdx.x % warpSize;
    const long long start = static_cast<long long>(blockIdx.x) * warps_per_block
                            + threadIdx.x / warpSize;
    const long long stride = static_cast<long long>(gridDim.x) * warps_per_block;
    for (long long cell = start; cell < rows * outputs; cell += stride) {
        const long long row = cell / outputs;
        const long long column = cell % outputs;
        double output = 0.0;
        for (long long group = 0; group < groups; ++group) {
            const long long activation_tile = row * groups + group;
            const long long weight_tile = column * groups + group;
            const auto* activation = activations + activation_tile * width;
            const auto* weight = weights + weight_tile * packed_width;
            const int dot = bits == 4 ? group_product<true>(activation, weight, width)
                                      : group_product<false>(activation, weight, width);
            if (lane == 0) {
                // A validated group can contribute at most 131072 * 127 * 127 to its dot.
                output += static_cast<double>(dot) * activation_scales[activation_tile]
                          * weight_scales[weight_tile];
            }
        }
        if (lane == 0) {
            result[cell] = output;
        }
    }
}
