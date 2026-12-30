/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_API_TEST_WRITE_CASE_VALIDATION_H
#define HCCL_API_TEST_WRITE_CASE_VALIDATION_H
#include <cstdint>
#include <limits>

// Window bounds reused from asccomm_api_bench; no SDK context layout is parsed.
namespace hccl_api_test_write {
// Bound byte offsets before kernel compilation, avoiding device 128-bit overflow helpers.
inline bool ValidWriteCase(uint64_t count, int64_t ranks, uint64_t width)
{
    if (ranks <= 0 || ranks > 384 || count == 0 || (width != 1 && width != 2 && width != 4 && width != 8) ||
        count % static_cast<uint64_t>(ranks) != 0 || count > std::numeric_limits<uint64_t>::max() / width)
        return false;
    const uint64_t peer = count / static_cast<uint64_t>(ranks) * width;
    if (peer > std::numeric_limits<uint64_t>::max() - 511)
        return false;
    const uint64_t stride = (peer + 511) / 512 * 512;
    return stride <= std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(ranks);
}
// ValidWriteCase has checked all multiplication and padding bounds.
inline bool RequiredWindowBytes(uint64_t count, int64_t ranks, uint64_t width, uint64_t &bytes)
{
    if (!ValidWriteCase(count, ranks, width))
        return false;
    const uint64_t peer = count / static_cast<uint64_t>(ranks) * width;
    bytes = (peer + 511) / 512 * 512 * static_cast<uint64_t>(ranks);
    return true;
}
} // namespace hccl_api_test_write
#endif
