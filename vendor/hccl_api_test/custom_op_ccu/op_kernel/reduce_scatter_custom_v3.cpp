#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#include "reduce_scatter_custom_v3_tiling.h"

using namespace AscendC;

namespace {
constexpr uint64_t WAIT_REPORT_MAGIC = 0xA5A55A5AA5A55A5AULL;
constexpr uint64_t NS_PER_CYCLE = 1ULL;
}

extern "C" __global__ __aicore__ void reduce_scatter_custom_v3(
    GM_ADDR input, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (GetBlockIdx() != 0 || workspace == nullptr || tiling == nullptr ||
        GetUserWorkspace(workspace) == nullptr) {
        return;
    }

    REGISTER_TILING_DEFAULT(ReduceScatterCustomV3TilingData);
    GET_TILING_DATA_WITH_STRUCT(ReduceScatterCustomV3TilingData, tiling_data, tiling);

    static constexpr HcclServerConfig HCCL_CFG = {CoreType::ON_AIC, 0};
    Hccl<HcclServerType::HCCL_SERVER_TYPE_CCU, HCCL_CFG> hccl;
    hccl.InitV2(GetHcclContext<HCCL_GROUP_ID_0>(), &tiling_data);
    hccl.SetCcTilingV2(offsetof(ReduceScatterCustomV3TilingData, mc2CcTiling));

    const auto handle = hccl.ReduceScatter<true>(input, output, tiling_data.param.count,
        HcclDataType(tiling_data.param.dataType),
        HcclReduceOp(tiling_data.param.reduceType), 0, 1);
    const int64_t waitStartCycle = GetSystemCycle();
    hccl.Wait(handle);
    const uint64_t waitNs =
        static_cast<uint64_t>(GetSystemCycle() - waitStartCycle) * NS_PER_CYCLE;
    hccl.Finalize();

    GlobalTensor<uint64_t> waitReport;
    waitReport.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(input));
    waitReport.SetValue(0, WAIT_REPORT_MAGIC);
    waitReport.SetValue(1, waitNs);
    DataCacheCleanAndInvalid<uint64_t, CacheLine::SINGLE_CACHE_LINE>(waitReport);
}
