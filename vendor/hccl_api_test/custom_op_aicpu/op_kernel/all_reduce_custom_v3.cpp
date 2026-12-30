#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#include "hccl_api_test_measurement.h"
#include "all_reduce_custom_v3_tiling.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void all_reduce_custom_v3(
    GM_ADDR input, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (GetBlockIdx() != 0 || workspace == nullptr || tiling == nullptr ||
        GetUserWorkspace(workspace) == nullptr) {
        return;
    }

    REGISTER_TILING_DEFAULT(AllReduceCustomV3TilingData);
    GET_TILING_DATA_WITH_STRUCT(AllReduceCustomV3TilingData, tiling_data, tiling);

    static constexpr HcclServerConfig HCCL_CFG = {CoreType::ON_AIC, 0};
    Hccl<HcclServerType::HCCL_SERVER_TYPE_AICPU, HCCL_CFG> hccl;
    hccl.InitV2(GetHcclContext<HCCL_GROUP_ID_0>(), &tiling_data);
    hccl.SetCcTilingV2(offsetof(AllReduceCustomV3TilingData, mc2CcTiling));

    const auto handle = hccl.AllReduce<HCCL_API_TEST_AUTO_COMMIT>(input, output, tiling_data.param.count,
        HcclDataType(tiling_data.param.dataType),
        HcclReduceOp(tiling_data.param.reduceType), 1);
    HcclApiTestCommit(hccl, handle);
    hccl.Wait(handle);
    hccl.Finalize();
}
