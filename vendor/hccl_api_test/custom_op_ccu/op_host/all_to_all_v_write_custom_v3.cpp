/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#include "../op_kernel/all_to_all_v_write_custom_v3_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include "common.h"
#include "write_case_validation.h"

namespace optiling {

constexpr int MAX_RANK_DIM = 384;

static ge::graphStatus AllToAllVWriteCustomTilingFunc(gert::TilingContext *context)
{
    if (CheckPerfTensor(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const auto *attrs = context->GetAttrs();
    if (attrs == nullptr) return ge::GRAPH_FAILED;
    const char *group = attrs->GetAttrPointer<char>(0);
    const auto *rank_attr = attrs->GetAttrPointer<int64_t>(2);
    const auto *receive_window = attrs->GetAttrPointer<int64_t>(6);
    const uint64_t input_count = GetInputElementCount(context);
    const auto input_type = context->GetInputDesc(0)->GetDataType();
    const auto output_type = context->GetOutputDesc(0)->GetDataType();
    const uint64_t type_size = GetDataTypeSizeUsed(input_type);
    if (group == nullptr || rank_attr == nullptr || *rank_attr <= 0 || *rank_attr > MAX_RANK_DIM ||
        receive_window == nullptr || *receive_window == 0 ||
        !hccl_api_test_write::ValidWriteCase(input_count, *rank_attr, type_size)) {
        ERROR_LOG("AllToAllVWrite requires equal-peer input and a valid SDK receive window");
        return ge::GRAPH_FAILED;
    }
    const int64_t rank_size = *rank_attr;
    context->SetBlockDim(HCCL_API_TEST_BLOCK_DIM);
    context->SetTilingKey(HCCL_API_TEST_TILING_KEY);
    const size_t workspace_size =
        platform_ascendc::PlatformAscendC(context->GetPlatformInfo()).GetLibApiWorkSpaceSize();
    // sendSizes/sendOffsets 各 2*rankDim 个 uint64（A/B 切分两段），走 GetUserWorkspace 前段。
    const size_t split_workspace_bytes =
        static_cast<size_t>(rank_size) * 2U * sizeof(uint64_t) * 2U;
    context->GetWorkspaceSizes(1)[0] = workspace_size + split_workspace_bytes;

    auto *tiling = context->GetTilingData<AllToAllVWriteCustomV3TilingData>();
    if (tiling == nullptr) return ge::GRAPH_FAILED;
    tiling->param.K = input_count / static_cast<uint64_t>(rank_size);
    tiling->param.dataType = GetHcclDataType(input_type);
    tiling->param.dataTypeSize = static_cast<uint32_t>(type_size);
    tiling->param.rankDim = static_cast<uint32_t>(rank_size);
    tiling->param.receiveWindow = static_cast<uint64_t>(*receive_window);

    AscendC::Mc2CcTilingConfig config(group, HCCL_CMD_HALF_ALLTOALLV,
        "", 0,
        GetHcclDataType(output_type), GetHcclDataType(input_type));
    config.SetStepSize(0);
    config.SetCommEngine(HCCL_API_TEST_CCU_TILING_ENGINE);
    if (ApplyForcedAlgConfig(config, "alltoallv_write") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (config.GetTiling(tiling->mc2InitTiling) != 0 || config.GetTiling(tiling->mc2CcTiling) != 0) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static graphStatus InferShape(gert::InferShapeContext *context)
{
    const auto *input = context->GetInputShape(0);
    const int64_t out_dim0 = *context->GetAttrs()->GetAttrPointer<int64_t>(2);
    auto *output = context->GetOutputShape(0);
    output->SetDimNum(0);
    output->AppendDim(input->GetDim(0) < 0 ? input->GetDim(0) : out_dim0);
    output->AppendDim(input->GetDim(1));
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class AllToAllVWriteCustomV3 : public OpDef {
public:
    explicit AllToAllVWriteCustomV3(const char *name) : OpDef(name)
    {
        this->Input("x1").ParamType(REQUIRED).DataType(HCCL_API_TEST_DTYPES)
            .Format(HCCL_API_TEST_FORMATS).UnknownShapeFormat(HCCL_API_TEST_FORMATS);
        this->Input("input_splits").ParamType(REQUIRED).DataType(HCCL_API_TEST_SPLIT_DTYPES)
            .Format(HCCL_API_TEST_FORMATS).UnknownShapeFormat(HCCL_API_TEST_FORMATS);
        this->Input("output_splits").ParamType(REQUIRED).DataType(HCCL_API_TEST_SPLIT_DTYPES)
            .Format(HCCL_API_TEST_FORMATS).UnknownShapeFormat(HCCL_API_TEST_FORMATS);
        this->Output("y").ParamType(REQUIRED).DataType(HCCL_API_TEST_DTYPES)
            .Format(HCCL_API_TEST_FORMATS).UnknownShapeFormat(HCCL_API_TEST_FORMATS);
        this->Attr("group").AttrType(REQUIRED).String();
        this->Attr("step_size").AttrType(OPTIONAL).Int(0);
        this->Attr("out_dim0").AttrType(OPTIONAL).Int(0);
        this->Attr("tile_k").AttrType(OPTIONAL).Int(512);
        this->Attr("sqrt1_flag").AttrType(OPTIONAL).Bool(false);
        this->Attr("sqrt2_flag").AttrType(OPTIONAL).Bool(false);
        this->Attr("receive_window").AttrType(REQUIRED).Int();
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true).DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false).PrecisionReduceFlag(true)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
            .ExtendCfgInfo("jitCompile.flag", "static_false")
            .ExtendCfgInfo("multiKernelSupportDynamicGraph.value", "multi_kernel");
        this->AICore().SetTiling(optiling::AllToAllVWriteCustomTilingFunc);
        this->AICore().AddConfig("ascend950", config);
        this->AICore().AddConfig("ascend960dt", config);
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->EnableFallBack();
        this->MC2().HcclGroup("group");
        this->MC2().HcclServerType(HcclServerType::CCU);
    }
};

OP_ADD(AllToAllVWriteCustomV3);
IMPL_OP(AllToAllVWriteCustomV3)
    .CalcOpParam(ge::CommonCcuMc2CalcParamFunc)
    .GenerateTask(ge::CommonCcuMc2GenTask);

}  // namespace ops
