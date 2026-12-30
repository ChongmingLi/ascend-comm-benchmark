#ifndef HCCL_API_TEST_CUSTOM_OP_COMMON_H
#define HCCL_API_TEST_CUSTOM_OP_COMMON_H

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "graph/arg_desc_info.h"
#include "graph/kernel_launch_info.h"
#include "register/op_impl_registry.h"
#include "tiling/tiling_api.h"

#include "hccl_api_test_alg_config.h"

#define INFO_LOG(fmt, args...) fprintf(stdout, "[INFO]  " fmt "\n", ##args)
#define ERROR_LOG(fmt, args...) fprintf(stderr, "[ERROR] " fmt "\n", ##args)

#define HCCL_API_TEST_DTYPES \
    {ge::DT_INT8, ge::DT_INT16, ge::DT_INT32, ge::DT_FLOAT, ge::DT_INT64, ge::DT_UINT64, \
     ge::DT_UINT8, ge::DT_UINT16, ge::DT_UINT32, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_DOUBLE, \
     ge::DT_FLOAT8_E8M0, ge::DataType::DT_FLOAT8_E4M3FN, ge::DataType::DT_FLOAT8_E5M2, \
     ge::DataType::DT_HIFLOAT8}

#define HCCL_API_TEST_SPLIT_DTYPES \
    {ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, \
     ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, \
     ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32}

#define HCCL_API_TEST_FORMATS \
    {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, \
     ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, \
     ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND}

namespace {

// The perf kernels have a single generic path and are compiled with the default function entry 0.
constexpr uint32_t HCCL_API_TEST_TILING_KEY = 0U;
constexpr uint32_t HCCL_API_TEST_BLOCK_DIM = 1U;
// Match the working CCU MC2 path; the communicator expansion mode selects CCU_MS or CCU_SCHED.
constexpr uint32_t HCCL_API_TEST_CCU_TILING_ENGINE = 6U;
constexpr char HCCL_GROUP_NAME[] = "group";

enum HcclCMDType {
    HCCL_CMD_ALLREDUCE = 2,
    HCCL_CMD_ALLGATHER = 6,
    HCCL_CMD_REDUCE_SCATTER = 7,
    HCCL_CMD_ALLTOALLV = 8,
    HCCL_CMD_ALLTOALL = 10,
    HCCL_CMD_HALF_ALLTOALLV = 20,
};

enum class HcclDataType : uint8_t {
    INT8 = 0,
    INT16 = 1,
    INT32 = 2,
    FP16 = 3,
    FP32 = 4,
    INT64 = 5,
    UINT64 = 6,
    UINT8 = 7,
    UINT16 = 8,
    UINT32 = 9,
    FP64 = 10,
    BFP16 = 11,
    HIF8 = 14,
    FP8E4M3 = 15,
    FP8E5M2 = 16,
    FP8E8M0 = 17,
};

const std::map<ge::DataType, HcclDataType> HCCL_DATA_TYPE_MAP = {
    {ge::DT_INT8, HcclDataType::INT8},
    {ge::DT_INT16, HcclDataType::INT16},
    {ge::DT_INT32, HcclDataType::INT32},
    {ge::DT_FLOAT16, HcclDataType::FP16},
    {ge::DT_FLOAT, HcclDataType::FP32},
    {ge::DT_INT64, HcclDataType::INT64},
    {ge::DT_UINT64, HcclDataType::UINT64},
    {ge::DT_UINT8, HcclDataType::UINT8},
    {ge::DT_UINT16, HcclDataType::UINT16},
    {ge::DT_UINT32, HcclDataType::UINT32},
    {ge::DT_DOUBLE, HcclDataType::FP64},
    {ge::DT_BF16, HcclDataType::BFP16},
    {ge::DT_HIFLOAT8, HcclDataType::HIF8},
    {ge::DT_FLOAT8_E4M3FN, HcclDataType::FP8E4M3},
    {ge::DT_FLOAT8_E5M2, HcclDataType::FP8E5M2},
    {ge::DT_FLOAT8_E8M0, HcclDataType::FP8E8M0},
};

ge::graphStatus CheckPerfTensor(gert::TilingContext *context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr ||
        context->GetInputDesc(0) == nullptr || context->GetOutputDesc(0) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto &shape = context->GetInputShape(0)->GetStorageShape();
    if (shape.GetDimNum() != 2 || shape.GetShapeSize() <= 0) {
        ERROR_LOG("Input must be a non-empty two-dimensional tensor");
        return ge::GRAPH_FAILED;
    }
    const auto input_format = context->GetInputDesc(0)->GetStorageFormat();
    const auto output_format = context->GetOutputDesc(0)->GetStorageFormat();
    if (input_format != ge::FORMAT_ND || output_format != ge::FORMAT_ND) {
        ERROR_LOG("Only ND format is supported");
        return ge::GRAPH_FAILED;
    }
    if (HCCL_DATA_TYPE_MAP.count(context->GetInputDesc(0)->GetDataType()) == 0 ||
        HCCL_DATA_TYPE_MAP.count(context->GetOutputDesc(0)->GetDataType()) == 0) {
        ERROR_LOG("Unsupported communication data type");
        return ge::GRAPH_FAILED;
    }
    if (context->GetInputDesc(0)->GetDataType() != context->GetOutputDesc(0)->GetDataType()) {
        ERROR_LOG("Input and output data types must be identical");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

uint64_t GetInputElementCount(gert::TilingContext *context)
{
    return static_cast<uint64_t>(context->GetInputShape(0)->GetStorageShape().GetShapeSize());
}

uint8_t GetHcclDataType(ge::DataType data_type)
{
    return static_cast<uint8_t>(HCCL_DATA_TYPE_MAP.at(data_type));
}

// tiling 侧需要字节数（kernel 的 rowBytes = K * dataTypeSize）。
size_t GetDataTypeSizeUsed(ge::DataType data_type)
{
    switch (data_type) {
        case ge::DT_INT8:
        case ge::DT_UINT8:
        case ge::DT_HIFLOAT8:
        case ge::DT_FLOAT8_E4M3FN:
        case ge::DT_FLOAT8_E5M2:
        case ge::DT_FLOAT8_E8M0:
            return 1U;
        case ge::DT_INT16:
        case ge::DT_UINT16:
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
            return 2U;
        case ge::DT_INT32:
        case ge::DT_UINT32:
        case ge::DT_FLOAT:
            return 4U;
        case ge::DT_INT64:
        case ge::DT_UINT64:
        case ge::DT_DOUBLE:
            return 8U;
        default:
            return 0U;
    }
}

ge::graphStatus ApplyForcedAlgConfig(AscendC::Mc2CcTilingConfig &config,
    const char *current_op)
{
    const std::string forced_operator = HCCL_API_TEST_ALG_OP;
    const std::string forced_algorithm = HCCL_API_TEST_ALG_CONFIG;
    if (forced_algorithm.empty() || forced_operator != current_op) {
        return ge::GRAPH_SUCCESS;
    }
    if (config.SetAlgConfig(forced_algorithm) != 0U) {
        ERROR_LOG("Failed to set algorithm %s for operator %s",
            forced_algorithm.c_str(), current_op);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

}  // namespace

namespace ge {

static Status CommonCcuMc2CalcParamFunc(gert::ExeResGenerationContext *context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    gert::StreamInfo stream_info;
    stream_info.name = "ccu server";
    stream_info.reuse_key = "ccu_stream";
    stream_info.depend_value_input_indices = {};
    stream_info.required = true;
    std::vector<gert::StreamInfo> stream_infos{stream_info};
    return context->SetAttachedStreamInfos(stream_infos);
}

static Status CommonCcuMc2GenTask(const gert::ExeResGenerationContext *context,
    std::vector<std::vector<uint8_t>> &tasks)
{
    if (context == nullptr || tasks.empty()) {
        return GRAPH_FAILED;
    }

    std::vector<std::string> ccu_groups{HCCL_GROUP_NAME};
    KernelLaunchInfo ccu_task = KernelLaunchInfo::CreateCcuTask(context, ccu_groups);
    KernelLaunchInfo aic_task = KernelLaunchInfo::LoadFromData(context, tasks.back());

    int64_t block_dim = -1;
    if (!context->GetIntAttrVal("tvm_blockdim", block_dim) || block_dim <= 0) {
        return GRAPH_FAILED;
    }
    aic_task.SetBlockDim(block_dim);

    const char *args_format = aic_task.GetArgsFormat();
    if (args_format == nullptr) {
        return GRAPH_FAILED;
    }
    std::vector<ArgDescInfo> args = ArgsFormatSerializer::Deserialize(args_format);
    args.insert(args.begin(), ArgDescInfo::CreateHiddenInput(HiddenInputSubType::kHcom));

    KernelLaunchInfo fusion_task = KernelLaunchInfo::CreateFusionTask(
        context, {ccu_task, aic_task});
    if (fusion_task.SetArgsFormat(ArgsFormatSerializer::Serialize(args).GetString()) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    const int64_t stream_id = context->GetStreamId();
    if (stream_id < 0) {
        return GRAPH_FAILED;
    }
    fusion_task.SetStreamId(stream_id);
    tasks.back() = fusion_task.Serialize();
    return GRAPH_SUCCESS;
}

}  // namespace ge

#endif
