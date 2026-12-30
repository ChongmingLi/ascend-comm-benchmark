# Copyright (c) 2026 Huawei Technologies Co., Ltd.

CXX := g++
ENVIRONMENT_HELPER := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))scripts/benchmark_environment.sh
# Command-line and environment overrides remain authoritative. Otherwise use
# the same sourced CANN/MPI environment as the benchmark and operator builds.
ifeq ($(origin ASCEND_DIR),undefined)
ASCEND_DIR := $(shell bash -c '. "$$1"; hccl_test_use_cann_environment /usr/local/Ascend/latest && hccl_test_cann_root' hccl-environment "$(ENVIRONMENT_HELPER)")
endif
# asc-devkit carries the MC2/CCU implementation, while the public Host HCCL
# header and libhccl may come from a matching base CANN package. Keep this
# separate so asc-devkit does not need to package duplicate HCCL artifacts.
HCCL_DIR ?= $(ASCEND_DIR)
ifeq ($(origin MPI_HOME),undefined)
MPI_HOME := $(shell bash -c '. "$$1"; hccl_test_mpi_root' hccl-environment "$(ENVIRONMENT_HELPER)")
endif
ifeq ($(origin CUSTOM_OP_DIR),undefined)
ifneq ($(strip $(ASCEND_CUSTOM_OPP_PATH)),)
CUSTOM_OP_VENDOR_PATHS := $(subst :, ,$(strip $(ASCEND_CUSTOM_OPP_PATH)))
ifneq ($(words $(CUSTOM_OP_VENDOR_PATHS)),1)
ifneq ($(MAKECMDGOALS),clean)
$(error ASCEND_CUSTOM_OPP_PATH must contain exactly one vendor path; set CUSTOM_OP_DIR to the test operator's op_api directory)
endif
endif
CUSTOM_OP_DIR := $(patsubst %/,%,$(firstword $(CUSTOM_OP_VENDOR_PATHS)))/op_api
else
CUSTOM_OP_DIR := $(patsubst %/,%,$(or $(strip $(ASCEND_OPP_PATH)),$(ASCEND_DIR)/opp))/vendors/customize/op_api
endif
endif

HCCL_HEADER := $(HCCL_DIR)/include/hccl/hccl.h
HCCL_LIBRARY := $(HCCL_DIR)/lib64/libhccl.so
HCCL_ARTIFACTS := $(HCCL_HEADER) $(HCCL_LIBRARY)

# The API tests are linked to the operator package installed by
# custom_op_ccu/build.sh.  Keep those installed artifacts as explicit
# prerequisites so a standalone `make` also rebuilds after the package changes.
CUSTOM_OP_API_LIB := $(CUSTOM_OP_DIR)/lib/libcust_opapi.so
CUSTOM_OP_API_HEADERS := \
	$(CUSTOM_OP_DIR)/include/aclnn_all_gather_custom_v3.h \
	$(CUSTOM_OP_DIR)/include/aclnn_reduce_scatter_custom_v3.h \
	$(CUSTOM_OP_DIR)/include/aclnn_all_reduce_custom_v3.h \
	$(CUSTOM_OP_DIR)/include/aclnn_all_to_all_custom_v3.h \
	$(CUSTOM_OP_DIR)/include/aclnn_all_to_all_v_custom_v3.h
CUSTOM_OP_API_ARTIFACTS := $(CUSTOM_OP_API_LIB) $(CUSTOM_OP_API_HEADERS)

COMMON_SRC := src/hccl_api_test.cc
COMMON_HDR := common/hccl_api_test_common.h common/inlier_statistics.h
OPBASE_DIR := opbase_test
BIN_DIR := bin
CUSTOM_OP_API_WRITE_HEADER := $(CUSTOM_OP_DIR)/include/aclnn_all_to_all_v_write_custom_v3.h
TARGETS := \
	$(BIN_DIR)/all_gather_test \
	$(BIN_DIR)/all_reduce_test \
	$(BIN_DIR)/reduce_scatter_test \
	$(BIN_DIR)/alltoall_test \
	$(BIN_DIR)/alltoallv_test
ifneq ($(wildcard $(CUSTOM_OP_API_WRITE_HEADER)),)
TARGETS += $(BIN_DIR)/alltoallv_write_test
endif

CXXFLAGS := -std=c++11 -O2 -Wall -Wextra -Werror \
	-fstack-protector-strong -fPIE -pie

INCLUDES := \
	-I$(HCCL_DIR)/include \
	-I$(ASCEND_DIR)/include \
	-I$(ASCEND_DIR)/include/acllib/include \
	-I$(ASCEND_DIR)/include/opp/include \
	-I$(ASCEND_DIR)/pkg_inc \
	-I$(ASCEND_DIR)/pkg_inc/profiling \
	-Icommon \
	-I$(CUSTOM_OP_DIR)/include \
	-I$(MPI_HOME)/include

LIB_DIRS := \
	-L$(ASCEND_DIR)/lib64 \
	-L$(HCCL_DIR)/lib64 \
	-L$(CUSTOM_OP_DIR)/lib \
	-L$(MPI_HOME)/lib

LIBS := \
	-Wl,--no-as-needed -lhcomm -lhccl \
	$(HCCL_LIBRARY) -lascendcl -lruntime -lacl_dvpp -lacl_cblas \
	-lc_sec -lopapi -lnnopbase -lascendalog -lerror_manager -lge_common_base \
	-lmsprofiler -lcust_opapi -lmpi -lpthread

LDFLAGS := -Wl,-z,relro -Wl,-z,now -Wl,-z,noexecstack \
	-Wl,--copy-dt-needed-entries \
	-Wl,-rpath,$(ASCEND_DIR)/lib64:$(HCCL_DIR)/lib64:$(CUSTOM_OP_DIR)/lib \
	-Wl,-rpath-link,$(HCCL_DIR)/lib64

.DEFAULT_GOAL := all

.PHONY: all clean

all: $(TARGETS)

# External SDK files are explicit prerequisites so changing the selected HCCL
# package relinks the tests and a partial asc-devkit installation gets a clear
# error instead of a compiler include failure.
$(HCCL_ARTIFACTS):
	@test -f "$@" || { \
		echo "Missing HCCL artifact: $@" >&2; \
		echo "Set HCCL_DIR to a matching CANN/HCCL package root." >&2; \
		exit 1; \
	}

define build_target
$(BIN_DIR)/$(1): $(COMMON_SRC) $(COMMON_HDR) $(OPBASE_DIR)/$(2) \
	$(OPBASE_DIR)/$(patsubst %.cc,%.h,$(2)) $(CUSTOM_OP_API_ARTIFACTS) $(3) $(HCCL_ARTIFACTS)
	@mkdir -p $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $(COMMON_SRC) $(OPBASE_DIR)/$(2) $(INCLUDES) $(LIB_DIRS) $(LDFLAGS) $(LIBS) -o $$@
	@printf '\033[0;32m%s compile completed\033[0m\n' "$$@"
endef

$(eval $(call build_target,all_gather_test,hccl_allgather_test.cc,))
$(eval $(call build_target,all_reduce_test,hccl_allreduce_test.cc,))
$(eval $(call build_target,reduce_scatter_test,hccl_reducescatter_test.cc,))
$(eval $(call build_target,alltoall_test,hccl_alltoall_test.cc,))
$(eval $(call build_target,alltoallv_test,hccl_alltoallv_test.cc,))
$(eval $(call build_target,alltoallv_write_test,hccl_alltoallv_write_test.cc,$(CUSTOM_OP_API_WRITE_HEADER) custom_op_ccu/op_host/write_case_validation.h))

clean:
	rm -rf $(BIN_DIR)
