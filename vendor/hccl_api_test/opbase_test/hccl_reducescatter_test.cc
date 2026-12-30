/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#include <limits>

#include "hccl_reducescatter_test.h"
#include "aclnn_reduce_scatter_custom_v3.h"

namespace hccl_api_test {

int HcclOpBaseReducescatterTest::hccl_op_base_test()
{
    return HcclOpBaseTest::hccl_op_base_test();
}

size_t HcclOpBaseReducescatterTest::init_malloc_Ksize_by_data()
{
    const uint64_t rank_size = static_cast<uint64_t>(context->rank_size);
    data->count = (data->count + rank_size - 1) / rank_size;
    if (data->count > std::numeric_limits<size_t>::max() / data->type_size / rank_size) return 0;
    return static_cast<size_t>(data->count * data->type_size);
}

void HcclOpBaseReducescatterTest::init_send_recv_size_by_data(size_t &send_bytes, size_t &recv_bytes)
{
    send_bytes = malloc_kSize * static_cast<size_t>(context->rank_size);
    recv_bytes = malloc_kSize;
}

bool HcclOpBaseReducescatterTest::init_case_shape()
{
    const uint64_t rank_size = static_cast<uint64_t>(context->rank_size);
    if (data->count > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / rank_size) return false;
    case_shape.input_count = data->count * rank_size;
    case_shape.output_count = data->count;
    case_shape.tile_m = static_cast<int64_t>(data->count);
    case_shape.input_shape = {static_cast<int64_t>(case_shape.input_count), 1};
    case_shape.output_shape = {static_cast<int64_t>(case_shape.output_count), 1};
    return FinalizeCaseShape(*dtype_info, false, case_shape);
}

int HcclOpBaseReducescatterTest::init_op_executor(CaseResources &res)
{
    uint64_t workspace_size = 0;
    aclOpExecutor *executor = nullptr;
    int ret = aclnnReduceScatterCustomV3GetWorkspaceSize(res.input.tensor,
        context->comm_name, ReduceOpValue(options->reduce_op), context->rank_size,
        case_shape.tile_m, 0, 0,
        res.output.tensor, &workspace_size, &executor);
    if (ret != ACL_SUCCESS) return ret;
    return PrepareSingleUseExecutor(*context, workspace_size, executor, res);
}

int HcclOpBaseReducescatterTest::execute_op(CaseResources &res, aclrtStream stream)
{
    if (res.executor == nullptr) return -1;
    aclOpExecutor *executor = res.executor;
    res.executor = nullptr;
    return aclnnReduceScatterCustomV3(res.workspace, res.workspace_size,
        executor, stream);
}

std::vector<uint8_t> HcclOpBaseReducescatterTest::build_expected() const
{
    return BuildReductionExpected(*context, *options, *dtype_info, case_shape);
}

bool HcclOpBaseReducescatterTest::reports_kernel_wait_time() const
{
    return true;
}

HcclTest *init_opbase_ptr(HcclTest *opbase)
{
    opbase = new HcclOpBaseReducescatterTest();
    opbase->need_ranksize_alignment = true;
    return opbase;
}

void delete_opbase_ptr(HcclTest *&opbase)
{
    delete opbase;
    opbase = nullptr;
}

}  // namespace hccl_api_test
