#ifndef HCCL_API_TEST_ALL_TO_ALL_V_TILING_H
#define HCCL_API_TEST_ALL_TO_ALL_V_TILING_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

struct AllToAllVPerfTiling {
    uint64_t peerCount;
    uint32_t rankDim;
    uint32_t dataType;
};

class AllToAllVCustomV3TilingData {
public:
    Mc2InitTiling mc2InitTiling;
    Mc2CcTiling mc2CcTiling;
    AllToAllVPerfTiling param;
};

#endif
