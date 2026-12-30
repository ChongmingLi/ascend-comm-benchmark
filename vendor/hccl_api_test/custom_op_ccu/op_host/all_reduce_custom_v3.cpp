#include "../op_kernel/all_reduce_custom_v3_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include "common.h"

namespace optiling {

static ge::graphStatus AllReduceCustomTilingFunc(gert::TilingContext *context)
{
    if (CheckPerfTensor(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const char *group = context->GetAttrs()->GetAttrPointer<char>(0);
    const int reduce_type = *context->GetAttrs()->GetAttrPointer<int>(1);
    if (group == nullptr || reduce_type < 0 || reduce_type > 3) {
        return ge::GRAPH_FAILED;
    }

    const auto input_type = context->GetInputDesc(0)->GetDataType();
    const auto output_type = context->GetOutputDesc(0)->GetDataType();
    context->SetBlockDim(HCCL_API_TEST_BLOCK_DIM);
    context->SetTilingKey(HCCL_API_TEST_TILING_KEY);
    const size_t workspace_size =
        platform_ascendc::PlatformAscendC(context->GetPlatformInfo()).GetLibApiWorkSpaceSize();
    context->GetWorkspaceSizes(1)[0] = workspace_size;

    auto *tiling = context->GetTilingData<AllReduceCustomV3TilingData>();
    tiling->param.count = GetInputElementCount(context);
    tiling->param.reduceType = static_cast<uint32_t>(reduce_type);
    tiling->param.dataType = GetHcclDataType(input_type);

    AscendC::Mc2CcTilingConfig config(group, HCCL_CMD_ALLREDUCE,
        "", reduce_type,
        GetHcclDataType(output_type), GetHcclDataType(input_type));
    config.SetReduceType(reduce_type, GetHcclDataType(output_type), GetHcclDataType(input_type));
    config.SetCommEngine(HCCL_API_TEST_CCU_TILING_ENGINE);
    if (ApplyForcedAlgConfig(config, "allreduce") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    config.GetTiling(tiling->mc2InitTiling);
    config.GetTiling(tiling->mc2CcTiling);
    // INFO_LOG("AllReduce count=%llu, blockDim=1, workingCore=AIC0",
    //     static_cast<unsigned long long>(tiling->param.count));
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

class AllReduceCustomV3 : public OpDef {
public:
    explicit AllReduceCustomV3(const char *name) : OpDef(name)
    {
        this->Input("x1").ParamType(REQUIRED).DataType(HCCL_API_TEST_DTYPES)
            .Format(HCCL_API_TEST_FORMATS).UnknownShapeFormat(HCCL_API_TEST_FORMATS);
        this->Output("y").ParamType(REQUIRED).DataType(HCCL_API_TEST_DTYPES)
            .Format(HCCL_API_TEST_FORMATS).UnknownShapeFormat(HCCL_API_TEST_FORMATS);
        this->Attr("group").AttrType(REQUIRED).String();
        this->Attr("reduceOp").AttrType(REQUIRED).Int();
        this->Attr("rank_size").AttrType(OPTIONAL).Int(8);
        this->Attr("tileM").AttrType(REQUIRED).Int();
        this->Attr("commTurn").AttrType(OPTIONAL).Int(0);
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true).DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false).PrecisionReduceFlag(true)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
            .ExtendCfgInfo("jitCompile.flag", "static_false")
            .ExtendCfgInfo("multiKernelSupportDynamicGraph.value", "multi_kernel");
        this->AICore().SetTiling(optiling::AllReduceCustomTilingFunc);
        this->AICore().AddConfig("ascend950", config);
        this->AICore().AddConfig("ascend960dt", config);
        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->EnableFallBack();
        this->MC2().HcclGroup("group");
        this->MC2().HcclServerType(HcclServerType::CCU);
    }
};

OP_ADD(AllReduceCustomV3);
IMPL_OP(AllReduceCustomV3)
    .CalcOpParam(ge::CommonCcuMc2CalcParamFunc)
    .GenerateTask(ge::CommonCcuMc2GenTask);

}  // namespace ops
