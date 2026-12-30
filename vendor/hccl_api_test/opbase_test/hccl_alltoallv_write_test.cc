/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#include <cstdio>
#include <limits>
#include "hccl/hccl_res.h"

#include "../custom_op_ccu/op_host/write_case_validation.h"

#include "hccl_alltoallv_write_test.h"
#include "aclnn_all_to_all_v_write_custom_v3.h"

namespace hccl_api_test {

int HcclOpBaseAlltoallvWriteTest::hccl_op_base_test()
{
    return HcclOpBaseTest::hccl_op_base_test();
}

size_t HcclOpBaseAlltoallvWriteTest::init_malloc_Ksize_by_data()
{
    if (!AlignAllToAllElementCount(data->count, context->rank_size) ||
        data->count > std::numeric_limits<size_t>::max() / data->type_size) return 0;
    return static_cast<size_t>(data->count * data->type_size);
}

void HcclOpBaseAlltoallvWriteTest::init_send_recv_size_by_data(size_t &send_bytes, size_t &recv_bytes)
{
    send_bytes = malloc_kSize;
    recv_bytes = malloc_kSize;
}

bool HcclOpBaseAlltoallvWriteTest::init_case_shape()
{
    case_shape.input_count = data->count;
    case_shape.output_count = data->count;
    case_shape.per_peer_count = data->count / static_cast<uint64_t>(context->rank_size);
    case_shape.tile_k = static_cast<int64_t>(case_shape.per_peer_count);
    case_shape.input_shape = {context->rank_size, static_cast<int64_t>(case_shape.per_peer_count)};
    case_shape.output_shape = case_shape.input_shape;
    return FinalizeCaseShape(*dtype_info, false, case_shape);
}

int HcclOpBaseAlltoallvWriteTest::init_buf_val(CaseResources &res)
{
    int ret = HcclOpBaseTest::init_buf_val(res);
    if (ret != ACL_SUCCESS) return ret;
    const uint64_t split_count = static_cast<uint64_t>(context->rank_size) * context->rank_size;
    std::vector<int32_t> splits(static_cast<size_t>(split_count), 1);
    const std::vector<int64_t> split_shape = {context->rank_size, context->rank_size};
    ret = CreateDeviceTensor(split_shape, ACL_INT32, sizeof(int32_t),
        splits.data(), res.input_splits);
    if (ret != ACL_SUCCESS) return ret;
    return CreateDeviceTensor(split_shape, ACL_INT32, sizeof(int32_t),
        splits.data(), res.output_splits);
}

int HcclOpBaseAlltoallvWriteTest::init_op_executor(CaseResources &res)
{
    // Query through the public SDK API instead of decoding kernel context fields.
    // This preparation is outside Event/Wait and uses the normal collective
    // executor-preparation failure path on every rank.
    void *receive_window = nullptr;
    uint64_t capacity = 0;
    const int window_ret = HcclGetHcclBuffer(context->comm, &receive_window, &capacity);
    if (window_ret != 0 || receive_window == nullptr) {
        std::fprintf(stderr, "%s HcclGetHcclBuffer failed, rank=%d, ret=%d, null_window=%d\n",
            op_name(), context->rank, window_ret, receive_window == nullptr ? 1 : 0);
        return window_ret != 0 ? window_ret : -1;
    }
    uint64_t required = 0;
    if (!hccl_api_test_write::RequiredWindowBytes(case_shape.input_count,
            context->rank_size, dtype_info->size, required) || capacity < required) {
        std::fprintf(stderr,
            "%s invalid write shape or communication window too small, rank=%d, "
            "required=%llu, capacity=%llu\n", op_name(), context->rank,
            static_cast<unsigned long long>(required), static_cast<unsigned long long>(capacity));
        return -1;
    }
    uint64_t workspace_size = 0;
    aclOpExecutor *executor = nullptr;
    int ret = aclnnAllToAllVWriteCustomV3GetWorkspaceSize(res.input.tensor,
        res.input_splits.tensor, res.output_splits.tensor,
        context->comm_name, 0, context->rank_size, case_shape.tile_k, 0, 0,
        static_cast<int64_t>(reinterpret_cast<uintptr_t>(receive_window)), res.output.tensor, &workspace_size, &executor);
    if (ret != ACL_SUCCESS) return ret;
    return PrepareSingleUseExecutor(*context, workspace_size, executor, res);
}

int HcclOpBaseAlltoallvWriteTest::execute_op(CaseResources &res, aclrtStream stream)
{
    if (res.executor == nullptr) return -1;
    aclOpExecutor *executor = res.executor;
    res.executor = nullptr;
    return aclnnAllToAllVWriteCustomV3(res.workspace, res.workspace_size,
        executor, stream);
}

std::vector<uint8_t> HcclOpBaseAlltoallvWriteTest::build_expected() const
{
    return BuildSourceOrderedExpected(*context, *dtype_info, case_shape, case_shape.per_peer_count);
}

bool HcclOpBaseAlltoallvWriteTest::reports_kernel_wait_time() const
{
    return true;
}

HcclTest *init_opbase_ptr(HcclTest *opbase)
{
    opbase = new HcclOpBaseAlltoallvWriteTest();
    opbase->need_ranksize_alignment = true;
    return opbase;
}

void delete_opbase_ptr(HcclTest *&opbase)
{
    delete opbase;
    opbase = nullptr;
}

}  // namespace hccl_api_test
