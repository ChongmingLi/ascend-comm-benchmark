/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#ifndef MC2_CCU_DIRECT_BENCH_COMMON_H
#define MC2_CCU_DIRECT_BENCH_COMMON_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "hccl/hccl.h"

namespace mc2_ccu_direct_bench {

// HcclCMDType values accepted by Mc2AcquireCcResCtx.
constexpr uint8_t MC2_CMD_ALLREDUCE = 2U;
constexpr uint8_t MC2_CMD_ALLGATHER = 6U;
constexpr uint8_t MC2_CMD_REDUCE_SCATTER = 7U;
constexpr uint8_t MC2_CMD_ALLTOALLV = 8U;
constexpr uint8_t MC2_CMD_ALLTOALL = 10U;
// OpExecuteConfig::CCU_SCHED; Mc2SetCcCommEngine accepts 2, 5 and 6.
constexpr uint8_t MC2_COMM_ENGINE_CCU_SCHED = 6U;
// HcclCommConfig::hcclOpExpansionMode uses HcclAccelerator values, CCU_SCHED is 6.
constexpr uint32_t CCU_SCHED_EXPANSION_MODE = 6U;
constexpr uint32_t MC2_CCU_DIRECT_BENCH_MAX_RANK_NUM = 32U;

struct Options {
    uint64_t min_bytes = 64ULL * 1024 * 1024;
    uint64_t max_bytes = 64ULL * 1024 * 1024;
    uint64_t step_bytes = 0;
    double step_factor = 1.0;
    int iters = 20;
    int warmup_iters = 10;
    int device_timeout_ms = 60000;
    int check = 1;
    int npus = -1;
    int block_dim = 1;
    bool gate = true;
    bool step_bytes_set = false;
    bool step_factor_set = false;
    std::string datatype = "fp16";
    std::string reduce_op = "sum";
    std::string alg_config = "sole[mesh]";
};

struct DTypeInfo {
    const char *name;
    uint8_t hccl_type;
    size_t size;
    bool zero_only_init;
};

enum class ShapeRule {
    ALLGATHER,
    ALLREDUCE,
    REDUCESCATTER,
    ALLTOALL,
};

typedef void (*LaunchFn)(uint32_t block_dim, void *stream, uint8_t *send_buf, uint8_t *recv_buf,
    uint8_t *mc2_context, uint64_t comm_count, uint32_t data_type, uint32_t reduce_op);

struct OpDescriptor {
    const char *name;
    uint8_t cc_type;
    ShapeRule shape_rule;
    bool is_reduction;
    bool data_size_uses_output;
    bool need_ranksize_alignment;
    // 0 means unlimited; AllToAllV is bounded by the client kernel stack arrays.
    uint32_t max_rank_num;
    LaunchFn launch;
};

struct CaseShape {
    uint64_t requested_bytes = 0;
    uint64_t input_count = 0;
    uint64_t output_count = 0;
    uint64_t input_bytes = 0;
    uint64_t output_bytes = 0;
    uint64_t data_bytes = 0;
    uint64_t comm_count = 0;
};

struct RuntimeContext {
    int rank = 0;
    int rank_size = 0;
    int device_id = 0;
    aclrtStream aicore_stream = nullptr;
    aclrtStream control_stream = nullptr;
    aclrtNotify aicore_gate = nullptr;
    aclrtEvent start_event = nullptr;
    aclrtEvent end_event = nullptr;
    HcclComm comm = nullptr;
    char comm_name[128] = {0};
};

// Provided by the per-operator translation unit linked into each binary.
const OpDescriptor &CurrentOp();

const std::vector<DTypeInfo> &SupportedDTypes();
const DTypeInfo *FindDType(const std::string &name);
int ReduceOpValue(const std::string &name);

bool ComputeCaseShape(const OpDescriptor &op, uint64_t requested_bytes, const DTypeInfo &dtype, int rank_size,
    CaseShape &shape);
void AlignOptionsLikeHccl(Options &options, const OpDescriptor &op, int rank_size);

std::vector<uint8_t> EncodeScalar(const DTypeInfo &dtype, int64_t value);
void FillRepeated(std::vector<uint8_t> &buffer, size_t byte_offset, uint64_t element_count,
    const std::vector<uint8_t> &scalar);
std::vector<uint8_t> BuildSourceOrderedExpected(int rank_size, const DTypeInfo &dtype, const CaseShape &shape,
    uint64_t block_count);
std::vector<uint8_t> BuildReductionExpected(int rank_size, const Options &options, const DTypeInfo &dtype,
    const CaseShape &shape);

}  // namespace mc2_ccu_direct_bench

#endif  // MC2_CCU_DIRECT_BENCH_COMMON_H
