#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#include "all_to_all_v_custom_v3_tiling.h"

using namespace AscendC;

namespace {
constexpr uint64_t WAIT_REPORT_MAGIC = 0xA5A55A5AA5A55A5AULL;
constexpr uint64_t NS_PER_CYCLE = 1ULL;
}

extern "C" __global__ __aicore__ void all_to_all_v_custom_v3(
    GM_ADDR input, GM_ADDR input_splits, GM_ADDR output_splits, GM_ADDR output,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (GetBlockIdx() != 0 || workspace == nullptr || tiling == nullptr ||
        GetUserWorkspace(workspace) == nullptr) {
        return;
    }
    (void)input_splits;
    (void)output_splits;

    REGISTER_TILING_DEFAULT(AllToAllVCustomV3TilingData);
    GET_TILING_DATA_WITH_STRUCT(AllToAllVCustomV3TilingData, tiling_data, tiling);

    constexpr uint32_t MAX_RANK_DIM = 384;
    const uint32_t rank_dim = tiling_data.param.rankDim;
    if (rank_dim == 0 || rank_dim > MAX_RANK_DIM) {
        return;
    }
    uint64_t send_counts[MAX_RANK_DIM] = {0};
    uint64_t recv_counts[MAX_RANK_DIM] = {0};
    uint64_t send_displacements[MAX_RANK_DIM] = {0};
    uint64_t recv_displacements[MAX_RANK_DIM] = {0};
    for (uint32_t rank = 0; rank < rank_dim; ++rank) {
        send_counts[rank] = tiling_data.param.peerCount;
        recv_counts[rank] = tiling_data.param.peerCount;
        send_displacements[rank] = static_cast<uint64_t>(rank) * tiling_data.param.peerCount;
        recv_displacements[rank] = static_cast<uint64_t>(rank) * tiling_data.param.peerCount;
    }

    static constexpr HcclServerConfig HCCL_CFG = {CoreType::ON_AIC, 0};
    Hccl<HcclServerType::HCCL_SERVER_TYPE_CCU, HCCL_CFG> hccl;
    hccl.InitV2(GetHcclContext<HCCL_GROUP_ID_0>(), &tiling_data);
    hccl.SetCcTilingV2(offsetof(AllToAllVCustomV3TilingData, mc2CcTiling));
    const auto data_type = HcclDataType(tiling_data.param.dataType);

    const auto handle = hccl.AlltoAllV<true>(input, send_counts, send_displacements, data_type,
        output, recv_counts, recv_displacements, data_type, 1);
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
