#include "test_utils.h"
#include "ops/awq/cpu.h"

TEST(AwqCpuTest, GroupedMatmul) {
  constexpr dim_t k = 256, n = 128;
  StorageView weight({k, n/8}, int32_t(0));
  StorageView zero({2, n/8}, int32_t(0));
  StorageView scale({2, n});
  const auto w = [](int i, int j) { return (i * 7 + j * 3 + i / 5) % 16; };
  const auto z = [](int g, int j) { return (g * 7 + j) % 16; };
  auto pack = [](StorageView& x, int i, int j, uint32_t v) {
    const int order[] = {0, 4, 1, 5, 2, 6, 3, 7};
    x.data<int32_t>()[i*n/8 + j/8] |= v << (4 * order[j%8]);
  };
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < k; ++i)
      pack(weight, i, j, w(i,j));
    for (int g = 0; g < 2; ++g) {
      pack(zero, g, j, z(g,j));
      scale.data<float>()[g*n+j] = (1 + g + j % 5) / 64.f;
    }
  }
  ops::repack_awq_cpu(weight);
  ops::repack_awq_cpu(zero);
  for (int m : {1, 8, 33}) {
    StorageView x({1, m, k}), y;
    for (int r = 0; r < m; ++r)
      for (int i = 0; i < k; ++i)
        x.data<float>()[r*k+i] = ((i % 255) - 127) * (1 + r % 4);
    ops::gemm_awq_cpu(x, weight, scale, zero, y);
    ASSERT_EQ(y.shape(), (Shape{1,m,n}));
    for (int r = 0; r < m; ++r)
      for (int j = 0; j < n; ++j) {
        float expected = 0;
        for (int i = 0; i < k; ++i)
          expected += x.data<float>()[r*k+i] * (w(i,j) - z(i/128,j)) * scale.data<float>()[i/128*n+j];
        EXPECT_NEAR(y.data<float>()[r*n+j], expected, 0.01f);
      }
  }
}
