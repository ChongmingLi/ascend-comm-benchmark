/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#include "../op_kernel/all_to_all_custom_v3_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include "common.h"

namespace optiling {

static ge::graphStatus AllToAllCustomTilingFunc(gert::TilingContext *context)
{
    if (CheckPerfTensor(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const char *group = context->GetAttrs()->GetAttrPointer<char>(0);
    const int rank_size = *context->GetAttrs()->GetAttrPointer<int>(1);
    const uint64_t input_count = GetInputElementCount(context);
    if (group == nullptr || rank_size <= 0 ||
        input_count % static_cast<uint64_t>(rank_size) != 0) {
        ERROR_LOG("AllToAll requires a valid group and inputCount divisible by rankSize");
        return ge::GRAPH_FAILED;
    }

    const auto input_type = context->GetInputDesc(0)->GetDataType();
    const auto output_type = context->GetOutputDesc(0)->GetDataType();
    context->SetBlockDim(HCCL_API_TEST_BLOCK_DIM);
    context->SetTilingKey(HCCL_API_TEST_TILING_KEY);
    const size_t workspace_size =
        platform_ascendc::PlatformAscendC(context->GetPlatformInfo()).GetLibApiWorkSpaceSize();
    context->GetWorkspaceSizes(1)[0] = workspace_size;

    auto *tiling = context->GetTilingData<AllToAllCustomV3TilingData>();
    tiling->param.peerCount = input_count / static_cast<uint64_t>(rank_size);
    tiling->param.dataType = GetHcclDataType(input_type);

    AscendC::Mc2CcTilingConfig config(group, HCCL_CMD_ALLTOALL,
        "", 0,
        GetHcclDataType(output_type), GetHcclDataType(input_type));
    config.SetCommEngine(HCCL_API_TEST_CCU_TILING_ENGINE);
    if (ApplyForcedAlgConfig(config, "alltoall") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    config.GetTiling(tiling->mc2InitTiling);
    config.GetTiling(tiling->mc2CcTiling);
    // INFO_LOG("AllToAll peerCount=%llu, rankSize=%d, blockDim=1, workingCore=AIC0",
    //     static_cast<unsigned long long>(tiling->param.peerCount), rank_size);
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static graphStatus InferShape(gert::InferShapeContext *context)
{
    *context->GetOutputShape(0) = *context->GetInputShape(0);
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class AllToAllCustomV3 : public OpDef {
public:
    explicit AllToAllCustomV3(const char *name) : OpDef(name)
    {
        this->Input("x1").ParamType(REQUIRED).DataType(HCCL_API_TEST_DTYPES)
            .Format(HCCL_API_TEST_FORMATS).UnknownShapeFormat(HCCL_API_TEST_FORMATS);
        this->Output("y").ParamType(REQUIRED).DataType(HCCL_API_TEST_DTYPES)
            .Format(HCCL_API_TEST_FORMATS).UnknownShapeFormat(HCCL_API_TEST_FORMATS);
        this->Attr("group").AttrType(REQUIRED).String();
        this->Attr("rank_size").AttrType(OPTIONAL).Int(8);
        this->Attr("tileM").AttrType(OPTIONAL).Int(128);
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true).DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false).PrecisionReduceFlag(true)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
            .ExtendCfgInfo("jitCompile.flag", "static_false")
            .ExtendCfgInfo("multiKernelSupportDynamicGraph.value", "multi_kernel");
        this->AICore().SetTiling(optiling::AllToAllCustomTilingFunc);
        this->AICore().AddConfig("ascend950", config);
        this->AICore().AddConfig("ascend960dt", config);
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->EnableFallBack();
        this->MC2().HcclGroup("group");
        this->MC2().HcclServerType(HcclServerType::CCU);
    }
};

OP_ADD(AllToAllCustomV3);
IMPL_OP(AllToAllCustomV3)
    .CalcOpParam(ge::CommonCcuMc2CalcParamFunc)
    .GenerateTask(ge::CommonCcuMc2GenTask);

}  // namespace ops
