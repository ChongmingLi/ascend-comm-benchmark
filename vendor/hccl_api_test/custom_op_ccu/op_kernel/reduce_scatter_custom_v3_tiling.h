#ifndef HCCL_API_TEST_REDUCE_SCATTER_TILING_H
#define HCCL_API_TEST_REDUCE_SCATTER_TILING_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

struct ReduceScatterPerfTiling {
    uint64_t count;
    uint32_t reduceType;
    uint32_t dataType;
};

class ReduceScatterCustomV3TilingData {
public:
    Mc2InitTiling mc2InitTiling;
    Mc2CcTiling mc2CcTiling;
    ReduceScatterPerfTiling param;
};

#endif
