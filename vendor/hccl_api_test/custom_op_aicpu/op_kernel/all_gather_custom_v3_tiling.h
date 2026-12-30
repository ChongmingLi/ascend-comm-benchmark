#ifndef HCCL_API_TEST_ALL_GATHER_TILING_H
#define HCCL_API_TEST_ALL_GATHER_TILING_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

struct AllGatherPerfTiling {
    uint64_t count;
    uint32_t dataType;
};

class AllGatherCustomV3TilingData {
public:
    Mc2InitTiling mc2InitTiling;
    Mc2CcTiling mc2CcTiling;
    AllGatherPerfTiling param;
};

#endif
