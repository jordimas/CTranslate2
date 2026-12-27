#include <ctranslate2/ops/awq/gemm.h>

namespace ctranslate2 {
  namespace ops {
    template <Device D, typename In, typename Out>
    void GemmAwq::compute(const StorageView&,
                          const StorageView&,
                          const StorageView&,
                          const StorageView&,
                          StorageView&) const {
      throw std::runtime_error("AWQ gemm is not applied for the cpu");
    }

#define DECLARE_IMPL(T)                                                 \
    template void                                                       \
    GemmAwq::compute<Device::CPU, T, int>(                             \
      const StorageView&,                                               \
      const StorageView&,                                               \
      const StorageView&,                                               \
      const StorageView&,                                               \
      StorageView&) const;

    DECLARE_IMPL(float16_t)
  }
}

#ifdef CT2_EXPERIMENTAL_AWQ_CPU
#include "cpu.h"
#include "ctranslate2/ops/quantize.h"
#include <dnnl.hpp>

namespace ctranslate2 {
  namespace ops {
    // AutoAWQ GEMM stores columns 0,2,4,6,1,3,5,7 from low to high.
    // Convert weights and zero points once, keeping two u4 values per byte.
    void repack_awq_cpu(StorageView& packed) {
      auto* words = packed.data<int32_t>();
      for (dim_t i = 0; i < packed.size(); ++i) {
        const uint32_t bits = words[i];
        uint32_t result = 0;
        for (int j = 0; j < 4; ++j) {
          result |= ((bits >> (4*j)) & 15u) << (8*j);
          result |= ((bits >> (16 + 4*j)) & 15u) << (8*j + 4);
        }
        words[i] = result;
      }
    }

    void gemm_awq_cpu(const StorageView& input,
                      const StorageView& weight,
                      const StorageView& scale,
                      const StorageView& zero,
                      StorageView& output) {
      using namespace dnnl;
      using dt = memory::data_type;
      using tag = memory::format_tag;
      const dim_t k = input.dim(-1);
      const dim_t m = input.size() / k;
      const dim_t n = scale.dim(-1);
      constexpr dim_t group = 128;
      if (input.dtype() != DataType::FLOAT32 || output.dtype() != DataType::FLOAT32
          || weight.dtype() != DataType::INT32 || zero.dtype() != DataType::INT32
          || scale.dtype() != DataType::FLOAT32 || k % group || n % 8
          || weight.shape() != Shape{k, n / 8} || scale.shape() != Shape{k / group, n}
          || zero.shape() != Shape{k / group, n / 8})
        throw std::invalid_argument("Expected CPU AWQ GEMM u4 weights with group size 128");

      StorageView src(DataType::INT8);
      StorageView factors;
      Quantize()(input, src, factors);
      for (dim_t i = 0; i < m; ++i)
        factors.data<float>()[i] = 1.f / factors.data<float>()[i];

      auto shape = input.shape();
      shape.at(shape.size() - 1) = n;
      output.resize(shape);
      static const engine eng(engine::kind::cpu, 0);
      stream queue(eng);
      const memory::desc a({m, k}, dt::s8, tag::ab);
      const memory::desc b({k, n}, dt::u4, tag::ab);
      const memory::desc c({m, n}, dt::f32, tag::ab);
      primitive_attr attr;
      attr.set_scales(DNNL_ARG_SRC, 3, {1, k}, dt::f32);
      attr.set_scales(DNNL_ARG_WEIGHTS, 3, {group, 1}, dt::f32);
      attr.set_zero_points(DNNL_ARG_WEIGHTS, 3, {group, 1}, dt::u4);
      const matmul op(matmul::primitive_desc(eng, a, b, c, attr));
      const auto view = [](const memory::desc& md, const StorageView& x) {
        return memory(md, eng, const_cast<void*>(x.buffer()));
      };
      op.execute(queue, {
        {DNNL_ARG_SRC, view(a, src)},
        {DNNL_ARG_WEIGHTS, view(b, weight)},
        {DNNL_ARG_DST, view(c, output)},
        {DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC, view({{m}, dt::f32, tag::a}, factors)},
        {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, view({{k/group, n}, dt::f32, tag::ab}, scale)},
        {DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_WEIGHTS, view({{k/group, n}, dt::u4, tag::ab}, zero)},
      });
      queue.wait();
    }
  }
}
#endif
