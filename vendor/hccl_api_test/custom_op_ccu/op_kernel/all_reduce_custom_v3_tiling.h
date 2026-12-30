#ifndef HCCL_API_TEST_ALL_REDUCE_TILING_H
#define HCCL_API_TEST_ALL_REDUCE_TILING_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

struct AllReducePerfTiling {
    uint64_t count;
    uint32_t reduceType;
    uint32_t dataType;
};

class AllReduceCustomV3TilingData {
public:
    Mc2InitTiling mc2InitTiling;
    Mc2CcTiling mc2CcTiling;
    AllReducePerfTiling param;
};

#endif
