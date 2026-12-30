/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#include <limits>

#include "hccl_alltoallv_test.h"
#include "aclnn_all_to_all_v_custom_v3.h"

namespace hccl_api_test {

int HcclOpBaseAlltoallvTest::hccl_op_base_test()
{
    return HcclOpBaseTest::hccl_op_base_test();
}

size_t HcclOpBaseAlltoallvTest::init_malloc_Ksize_by_data()
{
    if (!AlignAllToAllElementCount(data->count, context->rank_size) ||
        data->count > std::numeric_limits<size_t>::max() / data->type_size) return 0;
    return static_cast<size_t>(data->count * data->type_size);
}

void HcclOpBaseAlltoallvTest::init_send_recv_size_by_data(size_t &send_bytes, size_t &recv_bytes)
{
    send_bytes = malloc_kSize;
    recv_bytes = malloc_kSize;
}

bool HcclOpBaseAlltoallvTest::init_case_shape()
{
    case_shape.input_count = data->count;
    case_shape.output_count = data->count;
    case_shape.per_peer_count = data->count / static_cast<uint64_t>(context->rank_size);
    case_shape.tile_k = static_cast<int64_t>(case_shape.per_peer_count);
    case_shape.input_shape = {context->rank_size, static_cast<int64_t>(case_shape.per_peer_count)};
    case_shape.output_shape = case_shape.input_shape;
    return FinalizeCaseShape(*dtype_info, false, case_shape);
}

int HcclOpBaseAlltoallvTest::init_buf_val(CaseResources &res)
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

int HcclOpBaseAlltoallvTest::init_op_executor(CaseResources &res)
{
    uint64_t workspace_size = 0;
    aclOpExecutor *executor = nullptr;
    int ret = aclnnAllToAllVCustomV3GetWorkspaceSize(res.input.tensor,
        res.input_splits.tensor, res.output_splits.tensor,
        context->comm_name, 0, context->rank_size, case_shape.tile_k, 0, 0,
        res.output.tensor, &workspace_size, &executor);
    if (ret != ACL_SUCCESS) return ret;
    return PrepareSingleUseExecutor(*context, workspace_size, executor, res);
}

int HcclOpBaseAlltoallvTest::execute_op(CaseResources &res, aclrtStream stream)
{
    if (res.executor == nullptr) return -1;
    aclOpExecutor *executor = res.executor;
    res.executor = nullptr;
    return aclnnAllToAllVCustomV3(res.workspace, res.workspace_size,
        executor, stream);
}

std::vector<uint8_t> HcclOpBaseAlltoallvTest::build_expected() const
{
    return BuildSourceOrderedExpected(*context, *dtype_info, case_shape, case_shape.per_peer_count);
}

bool HcclOpBaseAlltoallvTest::reports_kernel_wait_time() const
{
    return true;
}

HcclTest *init_opbase_ptr(HcclTest *opbase)
{
    opbase = new HcclOpBaseAlltoallvTest();
    opbase->need_ranksize_alignment = true;
    return opbase;
}

void delete_opbase_ptr(HcclTest *&opbase)
{
    delete opbase;
    opbase = nullptr;
}

}  // namespace hccl_api_test
