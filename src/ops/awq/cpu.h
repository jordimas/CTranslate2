#pragma once

#include "ctranslate2/storage_view.h"

namespace ctranslate2 {
  namespace ops {
    void repack_awq_cpu(StorageView& packed);
    void gemm_awq_cpu(const StorageView& input,
                      const StorageView& weight,
                      const StorageView& scale,
                      const StorageView& zero,
                      StorageView& output);
  }
}
