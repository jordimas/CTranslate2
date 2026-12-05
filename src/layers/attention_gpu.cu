#include "layers/attention_utils.h"

#include "cuda/helpers.h"

namespace ctranslate2 {
  namespace layers {

    template <typename T>
    __global__ void mask_sliding_window_kernel(T* scores, const int32_t* ends,
                                               dim_t depth, dim_t window) {
      const dim_t row = blockIdx.x;
      const dim_t count = ends[row] - window;
      for (dim_t i = threadIdx.x; i < count && i < depth; i += blockDim.x)
        scores[row * depth + i] = -INFINITY;
    }

    template <typename T>
    void mask_sliding_window_gpu(T* scores, const int32_t* ends, dim_t rows, dim_t depth, dim_t window) {
      mask_sliding_window_kernel<<<rows, cuda::get_block_size(depth), 0, cuda::get_cuda_stream()>>>(
        cuda::device_cast(scores), ends, depth, window);
    }

    template void mask_sliding_window_gpu(float*, const int32_t*, dim_t, dim_t, dim_t);
    template void mask_sliding_window_gpu(float16_t*, const int32_t*, dim_t, dim_t, dim_t);
    template void mask_sliding_window_gpu(bfloat16_t*, const int32_t*, dim_t, dim_t, dim_t);

  }
}
