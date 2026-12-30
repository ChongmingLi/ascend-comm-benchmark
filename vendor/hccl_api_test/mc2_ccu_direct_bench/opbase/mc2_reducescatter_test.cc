/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#include "mc2_ccu_direct_bench_common.h"

namespace mc2_ccu_direct_bench {

extern "C" void mc2_reduce_scatter_do(uint32_t block_dim, void *stream, uint8_t *send_buf, uint8_t *recv_buf,
    uint8_t *mc2_context, uint64_t comm_count, uint32_t data_type, uint32_t reduce_op);

const OpDescriptor &CurrentOp()
{
    static const OpDescriptor op = {
        "ReduceScatter", MC2_CMD_REDUCE_SCATTER, ShapeRule::REDUCESCATTER, true, false, true, 0,
        mc2_reduce_scatter_do};
    return op;
}

}  // namespace mc2_ccu_direct_bench
