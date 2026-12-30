/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#ifndef HCCL_API_TEST_ALLTOALLV_WRITE_TEST_H
#define HCCL_API_TEST_ALLTOALLV_WRITE_TEST_H

#include "hccl_api_test_common.h"

namespace hccl_api_test {

class HcclOpBaseAlltoallvWriteTest : public HcclOpBaseTest {
public:
    const char *op_name() const override { return "AllToAllVWrite"; }
    int hccl_op_base_test() override;

protected:
    size_t init_malloc_Ksize_by_data() override;
    void init_send_recv_size_by_data(size_t &send_bytes, size_t &recv_bytes) override;
    bool init_case_shape() override;
    int init_buf_val(CaseResources &res) override;
    int init_op_executor(CaseResources &res) override;
    int execute_op(CaseResources &res, aclrtStream stream) override;
    std::vector<uint8_t> build_expected() const override;
    bool reports_kernel_wait_time() const override;
};

}  // namespace hccl_api_test

#endif
