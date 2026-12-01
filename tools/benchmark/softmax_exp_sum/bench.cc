#include "cpu/kernels.cc"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#ifndef _OPENMP
// Single-threaded stubs: only the per-row kernels are benchmarked, never parallel_for.
namespace ctranslate2 { namespace cpu {
  size_t get_num_threads() { return 1; }
  BS::light_thread_pool& get_thread_pool() { static BS::light_thread_pool pool(1); return pool; }
} }
#endif
using namespace ctranslate2; using namespace ctranslate2::cpu;
using V = Vec<float, TARGET_ISA>;
constexpr dim_t W = V::width;

// 0: master (4 passes)
static void sm_master(const float* x, float* y, dim_t size) {
  const auto m = reduce_max<TARGET_ISA>(x, size);
  const auto vm = V::load(m);
  auto f = [vm](vec_type<float, TARGET_ISA> v){ return V::exp(V::sub(v, vm)); };
  vectorized_unary_transform<TARGET_ISA>(x, y, size, f);
  const auto s = reduce_sum<TARGET_ISA>(y, size);
  mul<TARGET_ISA>(1.f / s, y, y, size);
}
// 1: the kernel: same code as the fused loop in cpu::softmax (src/cpu/kernels.cc)
static void sm_fused_exact(const float* x, float* y, dim_t size) {
  const auto x_max = reduce_max<TARGET_ISA>(x, size);
  using VecType = V;
  const auto vec_x_max = V::load(x_max);
  auto vec_exp_func = [vec_x_max](vec_type<float, TARGET_ISA> v){ return V::exp(V::sub(v, vec_x_max)); };
  float exp_sum;
  if (size <= VecType::width) {
    vectorized_unary_transform<TARGET_ISA>(x, y, size, vec_exp_func);
    exp_sum = reduce_sum<TARGET_ISA>(y, size);
  } else {
    const dim_t remaining = size % VecType::width;
    const dim_t main = size - remaining;
    if (remaining != 0)
      VecType::store(vec_exp_func(VecType::load(x + main, remaining)), y + main, remaining);
    auto vec_sum = VecType::load(0.f);
    for (dim_t j = 0; j < main; j += VecType::width) {
      const auto e = vec_exp_func(VecType::load(x + j));
      VecType::store(e, y + j);
      vec_sum = VecType::add(vec_sum, e);
    }
    exp_sum = VecType::reduce_add(vec_sum);
    for (dim_t j = main; j < size; ++j)
      exp_sum += y[j];
  }
  mul<TARGET_ISA>(static_cast<float>(1) / exp_sum, y, y, size);
}
// 2: pasted proposal naively via vectorized_map_reduce_all (scalar exp tail) + store
static void sm_fused_naive(const float* x, float* y, dim_t size) {
  const auto m = reduce_max<TARGET_ISA>(x, size);
  const auto vm = V::load(m);
  const dim_t rem = size % W, n = size - rem;
  float a;
  if (size <= W) { a = 0; for (dim_t i = 0; i < size; ++i) { y[i] = Vec<float>::exp(Vec<float>::sub(x[i], m)); a += y[i]; } }
  else {
    auto acc = V::load(0.f);
    for (dim_t i = 0; i < n; i += W) {
      auto e = V::exp(V::sub(V::load(x + i), vm));
      V::store(e, y + i); acc = V::add(acc, e);
    }
    a = V::reduce_add(acc);
    for (dim_t i = n; i < size; ++i) { y[i] = Vec<float>::exp(Vec<float>::sub(x[i], m)); a += y[i]; }
  }
  mul<TARGET_ISA>(1.f / a, y, y, size);
}
// 3: llama.cpp style: per-vector horizontal reduce into double, scalar tail
static void sm_llama(const float* x, float* y, dim_t size) {
  const auto m = reduce_max<TARGET_ISA>(x, size);
  const auto vm = V::load(m);
  double s = 0; dim_t i = 0;
  for (; i + W <= size; i += W) {
    auto e = V::exp(V::sub(V::load(x + i), vm));
    V::store(e, y + i);
    s += (double)V::reduce_add(e);
  }
  for (; i < size; ++i) { y[i] = Vec<float>::exp(Vec<float>::sub(x[i], m)); s += y[i]; }
  mul<TARGET_ISA>((float)(1.0 / s), y, y, size);
}
using Fn = void(*)(const float*, float*, dim_t);

// Exactness check against the 4-pass kernel. Rows of exactly one vector sum their lanes
// differently (sequentially in the 4-pass kernel): allow 1e-6 relative error there, require
// identical bits everywhere else.
static int verify() {
  std::mt19937 rng(7);
  int bad = 0; long checked = 0;
  std::vector<dim_t> sizes;
  for (dim_t s = 1; s <= 300; ++s) sizes.push_back(s);
  for (dim_t s : {511, 512, 513, 1000, 1023, 1025, 4095, 4097, 32001, 151936}) sizes.push_back(s);
  for (float scale : {0.1f, 1.f, 5.f, 30.f}) {
    std::normal_distribution<float> nd(0, scale);
    for (dim_t size : sizes) {
      std::vector<float> in(size), a(size), b(size);
      for (int rep = 0; rep < 3; ++rep) {
        for (auto& v : in) v = nd(rng);
        if (rep == 2 && size > 2) in[size / 2] = -INFINITY;
        sm_master(in.data(), a.data(), size);
        sm_fused_exact(in.data(), b.data(), size);
        ++checked;
        const bool ok = std::memcmp(a.data(), b.data(), size * sizeof(float)) == 0;
        if (!ok && bad++ < 10) std::printf("MISMATCH size=%ld scale=%g\n", (long)size, scale);
      }
    }
  }
  std::printf("verify: %ld rows checked, %d mismatches\n", checked, bad);
  return bad;
}

static const char* isa_name() {
#if defined(__AVX512F__)
  return "AVX512";
#elif defined(__AVX2__)
  return "AVX2";
#elif defined(USE_NEON)
  return "NEON";
#else
  return "GENERIC";
#endif
}

int main(int argc, char** argv) {
  if (argc > 1 && !std::strcmp(argv[1], "verify")) return verify() ? 1 : 0;
  const dim_t sizes[] = {7, 64, 127, 512, 1000, 4096, 32000, 151936};
  const char* names[] = {"master", "fused_exact", "fused_naive", "llama"};
  Fn fns[] = {sm_master, sm_fused_exact, sm_fused_naive, sm_llama};
  std::mt19937 rng(1); std::normal_distribution<float> nd(0, 3);
  std::printf("ISA=%s width=%d\n%8s", isa_name(), (int)W, "size");
  for (auto n : names) std::printf(" %12s", n);
  std::printf("   (ns/row; maxabs diff vs master, bitexact?)\n");
  for (dim_t size : sizes) {
    // total working set ~ 64MB -> rows cycle; also hot-cache variant via rows count
    for (int hot = 1; hot >= 0; --hot) {
      dim_t rows = hot ? std::max<dim_t>(1, 16384 / size) : std::max<dim_t>(1, (64<<20) / (size*4));
      std::vector<float> in(rows*size), out(rows*size), ref(size);
      for (auto& v : in) v = nd(rng);
      std::printf("%6ld%c", (long)size, hot ? 'h' : 'c');
      sm_master(in.data(), ref.data(), size);
      double base = 0; std::string diffs;
      for (int k = 0; k < 4; ++k) {
        double best = 1e30;
        for (int rep = 0; rep < 7; ++rep) {
          int iters = std::max<int>(1, (int)(2000000 / (rows*size)) + 1);
          auto t0 = std::chrono::steady_clock::now();
          for (int it = 0; it < iters; ++it)
            for (dim_t r = 0; r < rows; ++r) fns[k](in.data()+r*size, out.data()+r*size, size);
          auto t1 = std::chrono::steady_clock::now();
          best = std::min(best, std::chrono::duration<double, std::nano>(t1-t0).count()/(iters*rows));
        }
        fns[k](in.data(), out.data(), size);
        float md = 0; for (dim_t i = 0; i < size; ++i) md = std::max(md, std::abs(out[i]-ref[i]));
        char b[64]; std::snprintf(b, 64, " %s", md==0 ? "=" : "~"); diffs += b;
        if (k==0) base = best;
        std::printf(" %7.0f(%4.2fx)", best, base/best);
      }
      std::printf("  %s\n", diffs.c_str());
    }
  }
}
