#pragma once

namespace ctranslate2 {
  namespace cpu {

    // Return buffers freed on this thread directly to the backing allocator.
    class ScopedDisableCacheOnFree {
    public:
      ScopedDisableCacheOnFree();
      ~ScopedDisableCacheOnFree();

      ScopedDisableCacheOnFree(const ScopedDisableCacheOnFree&) = delete;
      ScopedDisableCacheOnFree& operator=(const ScopedDisableCacheOnFree&) = delete;
    };

  }
}
