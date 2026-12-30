#ifndef HCCL_API_TEST_ALL_TO_ALL_V_WRITE_TILING_H
#define HCCL_API_TEST_ALL_TO_ALL_V_WRITE_TILING_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

struct AllToAllVWritePerfTiling {
    uint64_t K;
    uint32_t dataType;
    uint32_t dataTypeSize;
    uint32_t rankDim;
    uint64_t receiveWindow;
};

class AllToAllVWriteCustomV3TilingData {
public:
    Mc2InitTiling mc2InitTiling;
    Mc2CcTiling mc2CcTiling;
    AllToAllVWritePerfTiling param;
};

#endif
