/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <getopt.h>
#include <limits>
#include <string>
#include <vector>

#include "../../common/inlier_statistics.h"

#include "mpi.h"
#include "acl/acl_prof.h"
#include "adv_api/hccl/hccl_mc2.h"
#include "mc2_ccu_direct_bench_common.h"

namespace mc2_ccu_direct_bench {

constexpr uint64_t KILO = 1024ULL;
constexpr uint64_t MEGA = KILO * KILO;
constexpr uint64_t GIGA = MEGA * KILO;
constexpr uint64_t HCCL_DATA_ALIGN_SIZE = 512;
constexpr uint64_t HCCL_DATA_ALIGN_THRESHOLD = 16ULL * MEGA;
constexpr uint64_t HCCL_ALLTOALL_GRANULARITY = 128;
constexpr size_t MAX_VERBOSE_MISMATCHES = 16;
constexpr int DEVICE_TIMEOUT_OPTION = 1000;
constexpr int BLOCK_DIM_OPTION = 1001;
constexpr int GATE_OPTION = 1002;
constexpr int ALG_OPTION = 1003;
constexpr int BEST_EFFORT_RELEASE_TIMEOUT_MS = 1000;
// Error code returned by CheckOpResSufficient when CCU resources are
// temporarily insufficient. The benchmark is CCU-only, so it reports the code
// instead of silently falling back to another engine.
constexpr int32_t MC2_CCU_ERR_RES_NOT_SUFFICIENT = 1043;

enum class ParseResult {
    OK,
    HELP,
    ERROR,
};

struct ProfileState {
    bool initialized = false;
    bool started = false;
    aclprofConfig *config = nullptr;
};

struct Mc2Resource {
    void *res_ctx = nullptr;
    uint32_t res_ctx_size = 0;
};

struct CaseBuffers {
    void *input = nullptr;
    void *output = nullptr;
    size_t input_bytes = 0;
    size_t output_bytes = 0;

    void Reset()
    {
        if (input != nullptr) {
            aclrtFree(input);
            input = nullptr;
        }
        if (output != nullptr) {
            aclrtFree(output);
            output = nullptr;
        }
        input_bytes = 0;
        output_bytes = 0;
    }
};

const std::vector<DTypeInfo> &SupportedDTypes()
{
    static const std::vector<DTypeInfo> types = {
        {"int8", HCCL_DATA_TYPE_INT8, 1, false},
        {"int16", HCCL_DATA_TYPE_INT16, 2, false},
        {"int32", HCCL_DATA_TYPE_INT32, 4, false},
        {"int64", HCCL_DATA_TYPE_INT64, 8, false},
        {"uint8", HCCL_DATA_TYPE_UINT8, 1, false},
        {"uint16", HCCL_DATA_TYPE_UINT16, 2, false},
        {"uint32", HCCL_DATA_TYPE_UINT32, 4, false},
        {"uint64", HCCL_DATA_TYPE_UINT64, 8, false},
        {"fp16", HCCL_DATA_TYPE_FP16, 2, false},
        {"fp32", HCCL_DATA_TYPE_FP32, 4, false},
        {"fp64", HCCL_DATA_TYPE_FP64, 8, false},
        {"bfp16", HCCL_DATA_TYPE_BFP16, 2, false},
        {"bf16", HCCL_DATA_TYPE_BFP16, 2, false},
        {"hif8", HCCL_DATA_TYPE_HIF8, 1, true},
        {"fp8e4m3", HCCL_DATA_TYPE_FP8E4M3, 1, true},
        {"fp8e5m2", HCCL_DATA_TYPE_FP8E5M2, 1, true},
        {"fp8e8m0", HCCL_DATA_TYPE_FP8E8M0, 1, true},
    };
    return types;
}

const DTypeInfo *FindDType(const std::string &name)
{
    const std::vector<DTypeInfo> &types = SupportedDTypes();
    for (size_t i = 0; i < types.size(); ++i) {
        if (name == types[i].name) {
            return &types[i];
        }
    }
    return nullptr;
}

int ReduceOpValue(const std::string &name)
{
    if (name == "prod") return static_cast<int>(HCCL_REDUCE_PROD);
    if (name == "max") return static_cast<int>(HCCL_REDUCE_MAX);
    if (name == "min") return static_cast<int>(HCCL_REDUCE_MIN);
    return static_cast<int>(HCCL_REDUCE_SUM);
}

bool ParseUnsigned(const char *text, uint64_t &value)
{
    if (text == nullptr || *text == '\0' || *text == '-') return false;
    errno = 0;
    char *end = nullptr;
    const unsigned long long parsed = std::strtoull(text, &end, 0);
    if (errno != 0 || end == text || *end != '\0') return false;
    value = static_cast<uint64_t>(parsed);
    return true;
}

bool ParseSize(const char *text, uint64_t &value)
{
    if (text == nullptr || *text == '\0' || *text == '-') return false;
    errno = 0;
    char *end = nullptr;
    const unsigned long long base = std::strtoull(text, &end, 0);
    if (errno != 0 || end == text) return false;
    uint64_t multiplier = 1;
    if (*end != '\0') {
        if (end[1] != '\0') return false;
        switch (*end) {
            case 'k': case 'K': multiplier = KILO; break;
            case 'm': case 'M': multiplier = MEGA; break;
            case 'g': case 'G': multiplier = GIGA; break;
            default: return false;
        }
    }
    if (base > std::numeric_limits<uint64_t>::max() / multiplier) return false;
    value = static_cast<uint64_t>(base) * multiplier;
    return value > 0;
}

bool ParseInt(const char *text, int &value)
{
    if (text == nullptr || *text == '\0') return false;
    errno = 0;
    char *end = nullptr;
    const long parsed = std::strtol(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0') return false;
    if (parsed < std::numeric_limits<int>::min() || parsed > std::numeric_limits<int>::max()) return false;
    value = static_cast<int>(parsed);
    return true;
}

void PrintHelp(const char *program)
{
    std::printf(
        "Usage: %s [options]\n"
        "  -b, --minbytes <bytes>       minimum data size (K/M/G suffix supported)\n"
        "  -e, --maxbytes <bytes>       maximum data size\n"
        "  -i, --stepbytes <bytes>      linear increment\n"
        "  -f, --stepfactor <factor>    multiplicative increment (>1)\n"
        "  -n, --iters <count>          measured iterations (default 20)\n"
        "  -w, --warmup_iters <count>   warmup iterations (default 10)\n"
        "  -d, --datatype <type>        input/output data type (default fp16)\n"
        "  -o, --op <sum|prod|min|max>  reduction operation (default sum)\n"
        "  -c, --check <0|1|2>          result verification level (default 1)\n"
        "  -p, --npus <count>           NPUs used per node\n"
        "      --alg <config>           algorithm config passed to Mc2SetCcAlgConfig (default sole[mesh])\n"
        "      --block-dim <count>      AIV block dim of the client kernel (default 1)\n"
        "      --gate <0|1>             gate the client stream with ACL Notify (default 1)\n"
        "      --device-timeout-ms <ms> device gate/sync timeout (default 60000)\n"
        "  -h, --help                   show this help\n",
        program);
}

void PrintBanner(const OpDescriptor &op)
{
    std::printf(
        "============================================================\n"
        "                 mc2_ccu_direct_bench (%s, direct launch)\n"
        "============================================================\n",
        op.name);
}

ParseResult ParseOptions(int argc, char **argv, Options &options)
{
    static const struct option long_options[] = {
        {"minbytes", required_argument, nullptr, 'b'},
        {"check", required_argument, nullptr, 'c'},
        {"datatype", required_argument, nullptr, 'd'},
        {"maxbytes", required_argument, nullptr, 'e'},
        {"stepfactor", required_argument, nullptr, 'f'},
        {"stepbytes", required_argument, nullptr, 'i'},
        {"iters", required_argument, nullptr, 'n'},
        {"op", required_argument, nullptr, 'o'},
        {"npus", required_argument, nullptr, 'p'},
        {"warmup_iters", required_argument, nullptr, 'w'},
        {"alg", required_argument, nullptr, ALG_OPTION},
        {"block-dim", required_argument, nullptr, BLOCK_DIM_OPTION},
        {"gate", required_argument, nullptr, GATE_OPTION},
        {"device-timeout-ms", required_argument, nullptr, DEVICE_TIMEOUT_OPTION},
        {"help", no_argument, nullptr, 'h'},
        {nullptr, 0, nullptr, 0},
    };

    int option_index = 0;
    int option = 0;
    while ((option = getopt_long(argc, argv, "b:c:d:e:f:i:n:o:p:w:h", long_options, &option_index)) != -1) {
        switch (option) {
            case 'b':
                if (!ParseSize(optarg, options.min_bytes)) {
                    std::fprintf(stderr, "Invalid minbytes: %s\n", optarg);
                    return ParseResult::ERROR;
                }
                break;
            case 'c':
                if (!ParseInt(optarg, options.check)) {
                    std::fprintf(stderr, "Invalid check value: %s\n", optarg);
                    return ParseResult::ERROR;
                }
                break;
            case 'd': options.datatype = optarg; break;
            case 'e':
                if (!ParseSize(optarg, options.max_bytes)) {
                    std::fprintf(stderr, "Invalid maxbytes: %s\n", optarg);
                    return ParseResult::ERROR;
                }
                break;
            case 'f': {
                errno = 0;
                char *end = nullptr;
                options.step_factor = std::strtod(optarg, &end);
                if (errno != 0 || end == optarg || *end != '\0') {
                    std::fprintf(stderr, "Invalid stepfactor: %s\n", optarg);
                    return ParseResult::ERROR;
                }
                options.step_factor_set = true;
                break;
            }
            case 'i':
                if (!ParseUnsigned(optarg, options.step_bytes)) {
                    std::fprintf(stderr, "Invalid stepbytes: %s\n", optarg);
                    return ParseResult::ERROR;
                }
                options.step_bytes_set = true;
                break;
            case 'n':
                if (!ParseInt(optarg, options.iters)) {
                    std::fprintf(stderr, "Invalid iters: %s\n", optarg);
                    return ParseResult::ERROR;
                }
                break;
            case 'o': options.reduce_op = optarg; break;
            case 'p':
                if (!ParseInt(optarg, options.npus)) {
                    std::fprintf(stderr, "Invalid npus: %s\n", optarg);
                    return ParseResult::ERROR;
                }
                break;
            case 'w':
                if (!ParseInt(optarg, options.warmup_iters)) {
                    std::fprintf(stderr, "Invalid warmup_iters: %s\n", optarg);
                    return ParseResult::ERROR;
                }
                break;
            case ALG_OPTION: options.alg_config = optarg; break;
            case BLOCK_DIM_OPTION:
                if (!ParseInt(optarg, options.block_dim)) {
                    std::fprintf(stderr, "Invalid block-dim: %s\n", optarg);
                    return ParseResult::ERROR;
                }
                break;
            case GATE_OPTION: {
                int gate = -1;
                if (!ParseInt(optarg, gate) || (gate != 0 && gate != 1)) {
                    std::fprintf(stderr, "Invalid gate value: %s\n", optarg);
                    return ParseResult::ERROR;
                }
                options.gate = gate != 0;
                break;
            }
            case DEVICE_TIMEOUT_OPTION:
                if (!ParseInt(optarg, options.device_timeout_ms)) {
                    std::fprintf(stderr, "Invalid device-timeout-ms: %s\n", optarg);
                    return ParseResult::ERROR;
                }
                break;
            case 'h': PrintHelp(argv[0]); return ParseResult::HELP;
            default: PrintHelp(argv[0]); return ParseResult::ERROR;
        }
    }
    if (optind != argc) {
        std::fprintf(stderr, "Unexpected argument: %s\n", argv[optind]);
        return ParseResult::ERROR;
    }
    return ParseResult::OK;
}

bool ValidateOptions(Options &options, int device_count, const OpDescriptor &op)
{
    if (FindDType(options.datatype) == nullptr) {
        std::fprintf(stderr, "Unsupported datatype: %s\n", options.datatype.c_str());
        return false;
    }
    static const char *reduce_ops[] = {"sum", "prod", "max", "min"};
    bool reduce_valid = false;
    for (size_t i = 0; i < sizeof(reduce_ops) / sizeof(reduce_ops[0]); ++i) {
        if (options.reduce_op == reduce_ops[i]) reduce_valid = true;
    }
    if (!reduce_valid) {
        std::fprintf(stderr, "Unsupported reduce operation: %s\n", options.reduce_op.c_str());
        return false;
    }
    if (!op.is_reduction && options.reduce_op != "sum") {
        std::fprintf(stderr, "Warning: -o/--op does not affect %s.\n", op.name);
    }
    if (options.iters <= 0 || options.warmup_iters < 0) {
        std::fprintf(stderr, "iters must be > 0 and warmup_iters must be >= 0.\n");
        return false;
    }
    if (options.device_timeout_ms <= 0) {
        std::fprintf(stderr, "device-timeout-ms must be greater than 0.\n");
        return false;
    }
    if (options.block_dim <= 0) {
        std::fprintf(stderr, "block-dim must be greater than 0.\n");
        return false;
    }
    if (options.check < 0 || options.check > 2) {
        std::fprintf(stderr, "check must be 0, 1, or 2.\n");
        return false;
    }
    if (options.min_bytes == 0 || options.max_bytes < options.min_bytes) {
        std::fprintf(stderr, "minbytes/maxbytes range is invalid.\n");
        return false;
    }
    if (options.step_factor_set && (!std::isfinite(options.step_factor) || options.step_factor <= 1.0)) {
        std::fprintf(stderr, "stepfactor must be greater than 1.\n");
        return false;
    }
    if (options.step_factor_set && options.step_bytes_set) {
        std::fprintf(stderr, "Warning: both stepfactor and stepbytes are set; stepfactor takes precedence.\n");
    }
    if (!options.step_factor_set && !options.step_bytes_set) {
        options.step_bytes = options.max_bytes == options.min_bytes ? 1 :
            std::max<uint64_t>(1, (options.max_bytes - options.min_bytes) / 10);
    }
    if (options.step_bytes_set && options.step_bytes == 0 && !options.step_factor_set) {
        std::fprintf(stderr, "stepbytes must be greater than 0 for a byte-step range.\n");
        return false;
    }
    if (options.npus == -1) options.npus = device_count;
    if (options.npus <= 0 || options.npus > device_count) {
        std::fprintf(stderr, "npus must be in [1, %d], current value is %d.\n", device_count, options.npus);
        return false;
    }
    return true;
}

void AlignOptionsLikeHccl(Options &options, const OpDescriptor &op, int rank_size)
{
    if (!op.need_ranksize_alignment) return;
    const uint64_t ranks = static_cast<uint64_t>(rank_size);
    const uint64_t large_alignment = ranks * HCCL_DATA_ALIGN_SIZE;
    const auto align_bytes = [ranks, large_alignment](uint64_t bytes) {
        bytes = std::max(bytes, ranks);
        const uint64_t alignment = bytes > HCCL_DATA_ALIGN_THRESHOLD ? large_alignment : ranks;
        return bytes / alignment * alignment;
    };
    options.min_bytes = align_bytes(options.min_bytes);
    options.max_bytes = align_bytes(options.max_bytes);
    if (options.step_bytes != 0) {
        options.step_bytes = (options.step_bytes + ranks - 1) / ranks * ranks;
    }
}

bool CheckedMultiply(uint64_t lhs, uint64_t rhs, uint64_t &result)
{
    if (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs) return false;
    result = lhs * rhs;
    return true;
}

bool AlignElementCount(uint64_t &count, uint64_t alignment)
{
    if (alignment == 0 || count > std::numeric_limits<uint64_t>::max() - (alignment - 1)) return false;
    count = (count + alignment - 1) / alignment * alignment;
    return true;
}

bool AlignAllToAllElementCount(uint64_t &count, int rank_size)
{
    const uint64_t ranks = static_cast<uint64_t>(rank_size);
    if (ranks > std::numeric_limits<uint64_t>::max() / HCCL_ALLTOALL_GRANULARITY) return false;
    const uint64_t large_alignment = ranks * HCCL_ALLTOALL_GRANULARITY;
    return AlignElementCount(count, count >= large_alignment ? large_alignment : ranks);
}

bool ComputeCaseShape(const OpDescriptor &op, uint64_t requested_bytes, const DTypeInfo &dtype, int rank_size,
    CaseShape &shape)
{
    shape = CaseShape();
    shape.requested_bytes = requested_bytes;
    const uint64_t ranks = static_cast<uint64_t>(rank_size);
    uint64_t count = requested_bytes / dtype.size + (requested_bytes % dtype.size == 0 ? 0 : 1);
    count = std::max<uint64_t>(1, count);

    switch (op.shape_rule) {
        case ShapeRule::ALLGATHER: {
            const uint64_t per_rank = (count + ranks - 1) / ranks;
            uint64_t output_count = 0;
            if (!CheckedMultiply(per_rank, ranks, output_count)) return false;
            shape.input_count = per_rank;
            shape.output_count = output_count;
            shape.comm_count = per_rank;
            break;
        }
        case ShapeRule::ALLREDUCE:
            shape.input_count = count;
            shape.output_count = count;
            shape.comm_count = count;
            break;
        case ShapeRule::REDUCESCATTER: {
            const uint64_t per_rank = (count + ranks - 1) / ranks;
            uint64_t input_count = 0;
            if (!CheckedMultiply(per_rank, ranks, input_count)) return false;
            shape.input_count = input_count;
            shape.output_count = per_rank;
            shape.comm_count = per_rank;
            break;
        }
        case ShapeRule::ALLTOALL: {
            if (!AlignAllToAllElementCount(count, rank_size)) return false;
            shape.input_count = count;
            shape.output_count = count;
            shape.comm_count = count / ranks;
            break;
        }
        default:
            return false;
    }
    if (!CheckedMultiply(shape.input_count, dtype.size, shape.input_bytes)) return false;
    if (!CheckedMultiply(shape.output_count, dtype.size, shape.output_bytes)) return false;
    shape.data_bytes = op.data_size_uses_output ? shape.output_bytes : shape.input_bytes;
    if (shape.input_bytes > std::numeric_limits<size_t>::max()) return false;
    if (shape.output_bytes > std::numeric_limits<size_t>::max()) return false;
    if (shape.input_count == 0 || shape.output_count == 0 || shape.comm_count == 0) return false;
    return true;
}

uint16_t FloatToHalf(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000U;
    const int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xffU) - 127 + 15;
    const uint32_t mantissa = bits & 0x7fffffU;
    if (exponent <= 0) {
        if (exponent < -10) return static_cast<uint16_t>(sign);
        const uint32_t shifted = (mantissa | 0x800000U) >> (1 - exponent);
        return static_cast<uint16_t>(sign | ((shifted + 0x1000U) >> 13));
    }
    if (exponent >= 31) return static_cast<uint16_t>(sign | 0x7c00U);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exponent) << 10) | ((mantissa + 0x1000U) >> 13));
}

uint16_t FloatToBfloat16(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<uint16_t>(bits >> 16);
}

template <typename T>
std::vector<uint8_t> ScalarBuffer(T value)
{
    std::vector<uint8_t> bytes(sizeof(T));
    std::memcpy(bytes.data(), &value, sizeof(T));
    return bytes;
}

std::vector<uint8_t> EncodeScalar(const DTypeInfo &dtype, int64_t value)
{
    const std::string name(dtype.name);
    if (dtype.zero_only_init) return std::vector<uint8_t>(dtype.size, 0);
    if (name == "int8") return ScalarBuffer<int8_t>(static_cast<int8_t>(value));
    if (name == "int16") return ScalarBuffer<int16_t>(static_cast<int16_t>(value));
    if (name == "int32") return ScalarBuffer<int32_t>(static_cast<int32_t>(value));
    if (name == "int64") return ScalarBuffer<int64_t>(value);
    if (name == "uint8") return ScalarBuffer<uint8_t>(static_cast<uint8_t>(value));
    if (name == "uint16") return ScalarBuffer<uint16_t>(static_cast<uint16_t>(value));
    if (name == "uint32") return ScalarBuffer<uint32_t>(static_cast<uint32_t>(value));
    if (name == "uint64") return ScalarBuffer<uint64_t>(static_cast<uint64_t>(value));
    if (name == "fp16") return ScalarBuffer<uint16_t>(FloatToHalf(static_cast<float>(value)));
    if (name == "bfp16" || name == "bf16") {
        return ScalarBuffer<uint16_t>(FloatToBfloat16(static_cast<float>(value)));
    }
    if (name == "fp32") return ScalarBuffer<float>(static_cast<float>(value));
    if (name == "fp64") return ScalarBuffer<double>(static_cast<double>(value));
    return std::vector<uint8_t>(dtype.size, 0);
}

void FillRepeated(std::vector<uint8_t> &buffer, size_t byte_offset, uint64_t element_count,
    const std::vector<uint8_t> &scalar)
{
    if (element_count == 0 || scalar.empty()) return;
    const size_t total_bytes = static_cast<size_t>(element_count * static_cast<uint64_t>(scalar.size()));
    if (byte_offset + total_bytes > buffer.size()) return;
    uint8_t *destination = buffer.data() + byte_offset;
    std::memcpy(destination, scalar.data(), scalar.size());
    size_t filled = scalar.size();
    while (filled < total_bytes) {
        const size_t copy_bytes = std::min(filled, total_bytes - filled);
        std::memcpy(destination + filled, destination, copy_bytes);
        filled += copy_bytes;
    }
}

std::vector<uint8_t> BuildSourceOrderedExpected(int rank_size, const DTypeInfo &dtype, const CaseShape &shape,
    uint64_t block_count)
{
    std::vector<uint8_t> expected(static_cast<size_t>(shape.output_bytes));
    const size_t block_bytes = static_cast<size_t>(block_count * dtype.size);
    for (int source = 0; source < rank_size; ++source) {
        const size_t offset = static_cast<size_t>(source) * block_bytes;
        FillRepeated(expected, offset, block_count, EncodeScalar(dtype, (source % 31) + 1));
    }
    return expected;
}

std::vector<uint8_t> BuildReductionExpected(int rank_size, const Options &options, const DTypeInfo &dtype,
    const CaseShape &shape)
{
    std::vector<uint8_t> expected(static_cast<size_t>(shape.output_bytes));
    int64_t result_value = 1;
    if (dtype.zero_only_init) {
        result_value = 0;
    } else if (options.reduce_op == "sum") {
        result_value = rank_size;
    }
    FillRepeated(expected, 0, shape.output_count, EncodeScalar(dtype, result_value));
    return expected;
}

uint64_t ExpectedBlockCount(const OpDescriptor &op, const CaseShape &shape)
{
    return op.shape_rule == ShapeRule::ALLGATHER ? shape.input_count : shape.comm_count;
}

int StartProfiling(int device_id, ProfileState &profile)
{
    const char *enabled_text = std::getenv("HCCL_TEST_PROFILING");
    if (enabled_text == nullptr || std::strcmp(enabled_text, "0") == 0) return 0;
    if (std::strcmp(enabled_text, "1") != 0) {
        std::fprintf(stderr, "HCCL_TEST_PROFILING must be 0 or 1.\n");
        return -1;
    }
    const char *path_text = std::getenv("HCCL_TEST_PROFILING_PATH");
    const std::string path = path_text == nullptr ? "/var/log/npu/profiling" : path_text;
    aclError ret = aclprofInit(path.c_str(), path.size());
    if (ret != ACL_SUCCESS) {
        std::fprintf(stderr, "aclprofInit failed, ret=%d, path=%s\n", ret, path.c_str());
        return ret;
    }
    profile.initialized = true;
    const uint32_t switches = ACL_PROF_ACL_API | ACL_PROF_TASK_TIME | ACL_PROF_AICORE_METRICS |
        ACL_PROF_AICPU | ACL_PROF_HCCL_TRACE | ACL_PROF_MSPROFTX | ACL_PROF_RUNTIME_API;
    uint32_t device = static_cast<uint32_t>(device_id);
    profile.config = aclprofCreateConfig(&device, 1, ACL_AICORE_PIPE_UTILIZATION, nullptr, switches);
    if (profile.config == nullptr) {
        std::fprintf(stderr, "aclprofCreateConfig failed.\n");
        return -1;
    }
    ret = aclprofStart(profile.config);
    if (ret != ACL_SUCCESS) {
        std::fprintf(stderr, "aclprofStart failed, ret=%d\n", ret);
        return ret;
    }
    profile.started = true;
    return 0;
}

void StopProfiling(ProfileState &profile)
{
    if (profile.started && profile.config != nullptr) {
        const aclError ret = aclprofStop(profile.config);
        if (ret != ACL_SUCCESS) std::fprintf(stderr, "aclprofStop failed, ret=%d\n", ret);
        profile.started = false;
    }
    if (profile.config != nullptr) {
        const aclError ret = aclprofDestroyConfig(profile.config);
        if (ret != ACL_SUCCESS) std::fprintf(stderr, "aclprofDestroyConfig failed, ret=%d\n", ret);
        profile.config = nullptr;
    }
    if (profile.initialized) {
        const aclError ret = aclprofFinalize();
        if (ret != ACL_SUCCESS) std::fprintf(stderr, "aclprofFinalize failed, ret=%d\n", ret);
        profile.initialized = false;
    }
}

int InitCommunicator(RuntimeContext &context)
{
    HcclRootInfo root_info = {};
    int root_status = 0;
    if (context.rank == 0) {
        const HcclResult ret = HcclGetRootInfo(&root_info);
        if (ret != HCCL_SUCCESS) {
            std::fprintf(stderr, "HcclGetRootInfo failed, ret=%d\n", ret);
            root_status = static_cast<int>(ret);
        }
    }
    int mpi_ret = MPI_Bcast(&root_status, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (mpi_ret != MPI_SUCCESS) {
        std::fprintf(stderr, "MPI_Bcast(root status) failed, rank=%d, ret=%d\n", context.rank, mpi_ret);
        return mpi_ret;
    }
    if (root_status != 0) return root_status;
    mpi_ret = MPI_Bcast(&root_info, HCCL_ROOT_INFO_BYTES, MPI_CHAR, 0, MPI_COMM_WORLD);
    if (mpi_ret != MPI_SUCCESS) {
        std::fprintf(stderr, "MPI_Bcast(root info) failed, rank=%d, ret=%d\n", context.rank, mpi_ret);
        return mpi_ret;
    }

    HcclCommConfig config = {};
    HcclCommConfigInit(&config);
    config.hcclWorldRankID = context.rank;
    config.hcclOpExpansionMode = CCU_SCHED_EXPANSION_MODE;
    HcclResult ret = HcclCommInitRootInfoConfig(context.rank_size, &root_info, context.rank, &config, &context.comm);
    if (ret != HCCL_SUCCESS) {
        std::fprintf(stderr, "HcclCommInitRootInfoConfig failed, rank=%d, ret=%d\n", context.rank, ret);
        return ret;
    }
    ret = HcclGetCommName(context.comm, context.comm_name);
    if (ret != HCCL_SUCCESS) {
        std::fprintf(stderr, "HcclGetCommName failed, rank=%d, ret=%d\n", context.rank, ret);
        return ret;
    }
    return 0;
}

// Mc2AcquireCcResCtx builds channels together with the peer ranks, so every
// rank has to call it for the same data size at the same time.
int AcquireCcResCtx(const RuntimeContext &context, const Options &options, const OpDescriptor &op,
    const DTypeInfo &dtype, Mc2Resource &resource)
{
    void *cc_args = nullptr;
    Mc2Result ret = Mc2GetCcArgs(&cc_args);
    if (ret != HCCL_SUCCESS || cc_args == nullptr) {
        std::fprintf(stderr, "Mc2GetCcArgs failed, rank=%d, ret=%u\n", context.rank, ret);
        return static_cast<int>(ret == HCCL_SUCCESS ? -1 : ret);
    }
    ret = Mc2SetCcCommEngine(cc_args, MC2_COMM_ENGINE_CCU_SCHED);
    if (ret == HCCL_SUCCESS) ret = Mc2SetCcSrcDataType(cc_args, dtype.hccl_type);
    if (ret == HCCL_SUCCESS) ret = Mc2SetCcDstDataType(cc_args, dtype.hccl_type);
    if (ret == HCCL_SUCCESS && op.is_reduction) {
        ret = Mc2SetCcReduceType(cc_args, static_cast<uint8_t>(ReduceOpValue(options.reduce_op)));
    }
    if (ret == HCCL_SUCCESS) {
        // Unlike AICPU_TS, the CCU path requires an explicit algorithm.
        // "sole[mesh]" matches every collective in the asc-comm ccu_builtin
        // examples and lets users force another algorithm with --alg.
        ret = Mc2SetCcAlgConfig(cc_args, options.alg_config.c_str());
    }
    if (ret == HCCL_SUCCESS) {
        const HcclResult check_ret = CheckOpResSufficient(context.comm, op.cc_type, cc_args);
        if (check_ret != HCCL_SUCCESS) {
            if (static_cast<int32_t>(check_ret) == MC2_CCU_ERR_RES_NOT_SUFFICIENT) {
                std::fprintf(stderr,
                    "CheckOpResSufficient reports insufficient CCU resources, rank=%d, op=%s.\n",
                    context.rank, op.name);
            } else {
                std::fprintf(
                    stderr, "CheckOpResSufficient failed, rank=%d, op=%s, ret=%d.\n", context.rank, op.name,
                    static_cast<int>(check_ret));
            }
            ret = check_ret;
        }
    }
    if (ret == HCCL_SUCCESS) {
        ret = Mc2AcquireCcResCtx(context.comm, op.cc_type, cc_args, &resource.res_ctx, &resource.res_ctx_size);
    }
    const Mc2Result free_ret = Mc2FreeCcArgs(cc_args);
    if (free_ret != HCCL_SUCCESS) {
        std::fprintf(stderr, "Mc2FreeCcArgs failed, rank=%d, ret=%u\n", context.rank, free_ret);
    }
    if (ret != HCCL_SUCCESS) {
        std::fprintf(stderr, "Mc2AcquireCcResCtx failed, rank=%d, op=%s, ret=%u\n", context.rank, op.name, ret);
        resource.res_ctx = nullptr;
        resource.res_ctx_size = 0;
        return static_cast<int>(ret);
    }
    if (resource.res_ctx == nullptr || resource.res_ctx_size == 0) {
        std::fprintf(stderr, "Mc2AcquireCcResCtx returned an empty context, rank=%d.\n", context.rank);
        return -1;
    }
    return 0;
}

[[noreturn]] void AbortRun(const RuntimeContext &context, bool gate_armed, const char *stage, int local_error)
{
    std::fprintf(stderr, "MC2 direct launch failed, rank=%d, stage=%s, local_error=%d; aborting MPI job.\n",
        context.rank, stage, local_error);
    if (gate_armed && context.control_stream != nullptr) {
        if (context.aicore_gate != nullptr) {
            (void)aclrtRecordNotify(context.aicore_gate, context.control_stream);
        }
        (void)aclrtSynchronizeStreamWithTimeout(context.control_stream, BEST_EFFORT_RELEASE_TIMEOUT_MS);
    }
    std::fflush(stdout);
    std::fflush(stderr);
    (void)MPI_Abort(MPI_COMM_WORLD, 1);
    std::_Exit(1);
}

uint32_t NotifyTimeoutSeconds(int timeout_ms)
{
    constexpr uint64_t MILLISECONDS_PER_SECOND = 1000;
    return static_cast<uint32_t>((static_cast<uint64_t>(timeout_ms) + MILLISECONDS_PER_SECOND - 1) /
        MILLISECONDS_PER_SECOND);
}

void AllreduceFailure(const RuntimeContext &context, bool gate_armed, const char *stage, int local_error)
{
    const int local_failure = local_error == 0 ? 0 : 1;
    int global_failure = 0;
    const int mpi_ret = MPI_Allreduce(&local_failure, &global_failure, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (mpi_ret != MPI_SUCCESS) AbortRun(context, gate_armed, "MPI_Allreduce", mpi_ret);
    if (global_failure != 0) AbortRun(context, gate_armed, stage, local_error);
}

bool AllRanksFailed(const RuntimeContext &context, const char *stage, int local_error)
{
    const int local[2] = {local_error == 0 ? 0 : 1, local_error == 0 ? 1 : 0};
    int global[2] = {0, 0};
    const int mpi_ret = MPI_Allreduce(local, global, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (mpi_ret != MPI_SUCCESS) AbortRun(context, false, "MPI_Allreduce", mpi_ret);
    if (global[0] == 0) return false;
    if (global[1] != 0) AbortRun(context, false, stage, local_error);
    return true;
}

int SynchronizeDataSizeStatus(const RuntimeContext &context, int local_status, uint64_t data_size)
{
    const int local_failed = local_status == 0 ? 0 : 1;
    int any_failed = 0;
    const int mpi_ret = MPI_Allreduce(&local_failed, &any_failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (mpi_ret != MPI_SUCCESS) {
        std::fprintf(stderr, "Data-size status MPI_Allreduce failed, rank=%d, data_size=%llu, ret=%d.\n",
            context.rank, static_cast<unsigned long long>(data_size), mpi_ret);
        return mpi_ret;
    }
    if (any_failed == 0) return 0;
    if (local_failed != 0) {
        std::fprintf(stderr, "Data-size test failed, rank=%d, data_size=%llu, local_status=%d.\n",
            context.rank, static_cast<unsigned long long>(data_size), local_status);
        return local_status;
    }
    if (context.rank == 0) {
        std::fprintf(stderr, "Data-size test failed on another rank, data_size=%llu.\n",
            static_cast<unsigned long long>(data_size));
    }
    return -1;
}

int PrepareBuffers(const RuntimeContext &context, const OpDescriptor &op, const DTypeInfo &dtype,
    const CaseShape &shape, CaseBuffers &buffers)
{
    std::vector<uint8_t> input(static_cast<size_t>(shape.input_bytes));
    const int64_t input_value = op.is_reduction ? 1 : (context.rank % 31) + 1;
    FillRepeated(input, 0, shape.input_count, EncodeScalar(dtype, input_value));

    buffers.input_bytes = static_cast<size_t>(shape.input_bytes);
    buffers.output_bytes = static_cast<size_t>(shape.output_bytes);
    aclError ret = aclrtMalloc(&buffers.input, buffers.input_bytes, ACL_MEM_MALLOC_HUGE_ONLY);
    if (ret != ACL_SUCCESS) {
        std::fprintf(stderr, "input aclrtMalloc failed, rank=%d, ret=%d, bytes=%zu\n", context.rank, ret,
            buffers.input_bytes);
        return ret;
    }
    ret = aclrtMalloc(&buffers.output, buffers.output_bytes, ACL_MEM_MALLOC_HUGE_ONLY);
    if (ret != ACL_SUCCESS) {
        std::fprintf(stderr, "output aclrtMalloc failed, rank=%d, ret=%d, bytes=%zu\n", context.rank, ret,
            buffers.output_bytes);
        return ret;
    }
    ret = aclrtMemcpy(buffers.input, buffers.input_bytes, input.data(), buffers.input_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        std::fprintf(stderr, "input host-to-device copy failed, rank=%d, ret=%d\n", context.rank, ret);
        return ret;
    }
    return 0;
}

int CheckResult(const RuntimeContext &context, const Options &options, const OpDescriptor &op,
    const DTypeInfo &dtype, const CaseShape &shape, const CaseBuffers &buffers)
{
    if (options.check == 0) return 0;
    std::vector<uint8_t> actual(static_cast<size_t>(shape.output_bytes));
    const aclError ret = aclrtMemcpy(actual.data(), actual.size(), buffers.output, buffers.output_bytes,
        ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != ACL_SUCCESS) {
        std::fprintf(stderr, "Device-to-host output copy failed, rank=%d, ret=%d\n", context.rank, ret);
        return 1;
    }
    const std::vector<uint8_t> expected = op.is_reduction ?
        BuildReductionExpected(context.rank_size, options, dtype, shape) :
        BuildSourceOrderedExpected(context.rank_size, dtype, shape, ExpectedBlockCount(op, shape));
    size_t mismatches = 0;
    for (size_t index = 0; index < actual.size(); ++index) {
        if (actual[index] == expected[index]) continue;
        if (options.check == 2 && mismatches < MAX_VERBOSE_MISMATCHES) {
            std::fprintf(stderr, "rank=%d mismatch byte=%zu actual=0x%02x expected=0x%02x\n", context.rank, index,
                static_cast<unsigned>(actual[index]), static_cast<unsigned>(expected[index]));
        }
        ++mismatches;
    }
    if (mismatches != 0) {
        std::fprintf(stderr, "rank=%d verification failed: %zu/%zu bytes mismatch.\n", context.rank, mismatches,
            actual.size());
        return 1;
    }
    return 0;
}

int LaunchOnce(const RuntimeContext &context, const Options &options, const OpDescriptor &op,
    const DTypeInfo &dtype, const CaseShape &shape, const CaseBuffers &buffers, const Mc2Resource &resource)
{
    // CCU has no host-submitted AICPU server task; passing nullptr is required
    // by the direct API and makes the AICore client kernel the launch unit.
    const Mc2Result launch_ret = Mc2CcKernelLaunch(nullptr, resource.res_ctx, resource.res_ctx_size);
    if (launch_ret != HCCL_SUCCESS) {
        std::fprintf(stderr, "Mc2CcKernelLaunch failed, rank=%d, op=%s, ret=%u\n", context.rank, op.name, launch_ret);
        return static_cast<int>(launch_ret);
    }
    op.launch(static_cast<uint32_t>(options.block_dim), context.aicore_stream,
        static_cast<uint8_t *>(buffers.input), static_cast<uint8_t *>(buffers.output),
        static_cast<uint8_t *>(resource.res_ctx), shape.comm_count, static_cast<uint32_t>(dtype.hccl_type),
        static_cast<uint32_t>(ReduceOpValue(options.reduce_op)));
    return 0;
}

int ArmGate(const RuntimeContext &context, const Options &options)
{
    if (!options.gate) return ACL_SUCCESS;
    const uint32_t timeout = NotifyTimeoutSeconds(options.device_timeout_ms);
    aclError ret = aclrtWaitAndResetNotify(context.aicore_gate, context.aicore_stream, timeout);
    if (ret != ACL_SUCCESS) {
        std::fprintf(stderr, "aclrtWaitAndResetNotify(client) failed, rank=%d, ret=%d\n", context.rank, ret);
        return ret;
    }
    return ACL_SUCCESS;
}

int ReleaseGate(const RuntimeContext &context, const Options &options)
{
    if (!options.gate) return ACL_SUCCESS;
    aclError ret = aclrtRecordNotify(context.aicore_gate, context.control_stream);
    if (ret == ACL_SUCCESS) {
        ret = aclrtSynchronizeStreamWithTimeout(context.control_stream, options.device_timeout_ms);
    }
    if (ret != ACL_SUCCESS) {
        std::fprintf(stderr, "notify release failed, rank=%d, ret=%d\n", context.rank, ret);
    }
    return ret;
}

int SynchronizeClientStream(const RuntimeContext &context, const Options &options)
{
    const aclError ret = aclrtSynchronizeStreamWithTimeout(context.aicore_stream, options.device_timeout_ms);
    if (ret != ACL_SUCCESS) {
        std::fprintf(stderr, "client stream synchronization failed, rank=%d, ret=%d\n", context.rank, ret);
        return ret;
    }
    return ACL_SUCCESS;
}

int PrintExecutionTime(
    const RuntimeContext& context, const Options& options, const OpDescriptor& op, const DTypeInfo& dtype,
    const CaseShape& shape, int check_err, bool& print_header, const std::vector<double>& root_rank_time_us,
    const std::vector<double>& rank_spread_us)
{
    int local_error = 0;
    if (context.rank == 0) {
        if (root_rank_time_us.empty() || root_rank_time_us.size() != rank_spread_us.size()) {
            std::fprintf(stderr, "timing statistics are empty or inconsistent.\n");
            local_error = 1;
        }
        for (size_t index = 0; local_error == 0 && index < root_rank_time_us.size(); ++index) {
            if (!std::isfinite(root_rank_time_us[index]) || root_rank_time_us[index] < 0.0 ||
                !std::isfinite(rank_spread_us[index]) || rank_spread_us[index] < 0.0) {
                std::fprintf(stderr, "timing statistics contain an invalid value at iteration %zu.\n", index);
                local_error = 1;
            }
        }
        if (local_error == 0) {
            double total_time_us = 0.0;
            double total_spread_us = 0.0;
            for (size_t index = 0; index < root_rank_time_us.size(); ++index) {
                total_time_us += root_rank_time_us[index];
                total_spread_us += rank_spread_us[index];
            }
            const double mean_time_us = total_time_us / static_cast<double>(root_rank_time_us.size());
            const double mean_spread_us = total_spread_us / static_cast<double>(rank_spread_us.size());
            std::vector<double> sorted_time_us = root_rank_time_us;
            std::sort(sorted_time_us.begin(), sorted_time_us.end());
            const size_t p50_index = static_cast<size_t>(
                std::ceil(0.50 * static_cast<double>(sorted_time_us.size()))) - 1U;
            const size_t p95_index = static_cast<size_t>(
                std::ceil(0.95 * static_cast<double>(sorted_time_us.size()))) - 1U;
            hccl_api_test::BenchTimingStatistics statistics;
            statistics.communication = hccl_api_test::SummarizeInliers(root_rank_time_us);
            statistics.event_mean = statistics.communication.mean;
            const double algorithm_bandwidth =
                statistics.communication.mean > 0.0 ?
                    static_cast<double>(shape.data_bytes) / statistics.communication.mean * 1.0e-3 :
                    0.0;
            statistics.bandwidth_gbps = algorithm_bandwidth;
            hccl_api_test::PrintInlierStatistics(op.name, dtype.name, shape.requested_bytes, statistics);
            if (print_header) {
                std::printf(
                    "%-18s | %-14s | %-18s | %-14s | %-14s | %-20s | %-22s | %s\n", "data_size(Bytes)", "mean_time(us)",
                    "内点均值(us)", "p50_time(us)", "p95_time(us)", "mean_rank_spread(us)", "alg_bandwidth(GB/s)",
                    "check_result");
                print_header = false;
            }
            const char *check_text = options.check == 0 ? "NULL" : (check_err == 0 ? "success" : "failed");
            std::printf(
                "%-18llu | %-14.2f | %-18.2f | %-14.2f | %-14.2f | %-20.2f | %-22.5f | %s\n",
                static_cast<unsigned long long>(shape.requested_bytes), mean_time_us, statistics.communication.mean,
                sorted_time_us[p50_index], sorted_time_us[p95_index], mean_spread_us, algorithm_bandwidth, check_text);
        }
    }
    int global_error = 0;
    const int mpi_ret = MPI_Allreduce(&local_error, &global_error, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    return mpi_ret == MPI_SUCCESS && global_error == 0 ? 0 : -1;
}

int RunDataSize(RuntimeContext &context, const Options &options, const OpDescriptor &op, const DTypeInfo &dtype,
    uint64_t requested_bytes, bool &print_header)
{
    CaseShape shape;
    if (!ComputeCaseShape(op, requested_bytes, dtype, context.rank_size, shape)) {
        std::fprintf(stderr, "%s cannot derive a case shape for %llu bytes, rank=%d.\n", op.name,
            static_cast<unsigned long long>(requested_bytes), context.rank);
        return -1;
    }

    CaseBuffers buffers;
    int ret = PrepareBuffers(context, op, dtype, shape, buffers);
    if (AllRanksFailed(context, "buffer preparation", ret)) {
        buffers.Reset();
        return -1;
    }

    Mc2Resource resource;
    ret = AcquireCcResCtx(context, options, op, dtype, resource);
    if (AllRanksFailed(context, "Mc2AcquireCcResCtx", ret)) {
        buffers.Reset();
        return -1;
    }
    MPI_Barrier(MPI_COMM_WORLD);

    for (int iteration = 0; iteration < options.warmup_iters; ++iteration) {
        if (options.gate) {
            ret = ArmGate(context, options);
        } else {
            MPI_Barrier(MPI_COMM_WORLD);
            ret = ACL_SUCCESS;
        }
        if (ret == ACL_SUCCESS) ret = LaunchOnce(context, options, op, dtype, shape, buffers, resource);
        const bool gate_armed = options.gate && ret == ACL_SUCCESS;
        AllreduceFailure(context, gate_armed, "warmup launch", ret);
        ret = ReleaseGate(context, options);
        AllreduceFailure(context, gate_armed, "warmup notify release", ret);
        ret = SynchronizeClientStream(context, options);
        AllreduceFailure(context, gate_armed, "warmup client stream synchronization", ret);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    std::vector<double> root_rank_time_us;
    if (context.rank == 0) root_rank_time_us.resize(static_cast<size_t>(options.iters), 0.0);
    std::vector<double> rank_spread_us(static_cast<size_t>(options.iters), 0.0);
    for (int iteration = 0; iteration < options.iters; ++iteration) {
        bool gate_armed = false;
        int submission_ret = ACL_SUCCESS;
        if (options.gate) {
            submission_ret = ArmGate(context, options);
            gate_armed = submission_ret == ACL_SUCCESS;
        } else {
            MPI_Barrier(MPI_COMM_WORLD);
        }
        if (submission_ret == ACL_SUCCESS) {
            submission_ret = aclrtRecordEvent(context.start_event, context.aicore_stream);
        }
        if (submission_ret == ACL_SUCCESS) {
            submission_ret = LaunchOnce(context, options, op, dtype, shape, buffers, resource);
        }
        if (submission_ret == ACL_SUCCESS) {
            submission_ret = aclrtRecordEvent(context.end_event, context.aicore_stream);
        }
        AllreduceFailure(context, gate_armed, "task submission", submission_ret);

        const int release_ret = ReleaseGate(context, options);
        AllreduceFailure(context, gate_armed, "notify release", release_ret);
        const int synchronize_ret = SynchronizeClientStream(context, options);
        AllreduceFailure(context, gate_armed, "client stream synchronization", synchronize_ret);

        float elapsed_ms = 0.0F;
        const int elapsed_ret = aclrtEventElapsedTime(&elapsed_ms, context.start_event, context.end_event);
        const int local_elapsed_error = elapsed_ret == ACL_SUCCESS ? 0 : 1;
        int elapsed_error = 0;
        MPI_Allreduce(&local_elapsed_error, &elapsed_error, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if (elapsed_error != 0) {
            if (elapsed_ret != ACL_SUCCESS) {
                std::fprintf(stderr, "event elapsed-time failed, rank=%d, iteration=%d, ret=%d.\n", context.rank,
                    iteration, elapsed_ret);
            }
            buffers.Reset();
            return -1;
        }
        const double local_time_us = static_cast<double>(elapsed_ms) * 1000.0;
        double max_time_us = 0.0;
        double min_time_us = 0.0;
        MPI_Allreduce(&local_time_us, &max_time_us, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&local_time_us, &min_time_us, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        if (context.rank == 0) root_rank_time_us[static_cast<size_t>(iteration)] = local_time_us;
        rank_spread_us[static_cast<size_t>(iteration)] = max_time_us - min_time_us;
    }

    const int local_check = CheckResult(context, options, op, dtype, shape, buffers);
    int check_err = 0;
    MPI_Allreduce(&local_check, &check_err, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    ret = PrintExecutionTime(
        context, options, op, dtype, shape, check_err, print_header, root_rank_time_us, rank_spread_us);
    buffers.Reset();
    MPI_Barrier(MPI_COMM_WORLD);
    return check_err == 0 && ret == 0 ? 0 : -1;
}

int RunAllDataSizes(RuntimeContext &context, const Options &options, const OpDescriptor &op, const DTypeInfo &dtype)
{
    if (context.rank == 0) {
        std::printf("op=%s datatype=%s ranks=%d npus_per_node=%d accelerator=ccu_sched launch=mc2_ccu_direct "
            "iters=%d warmup=%d block_dim=%d gate=%d time_mode=device\n",
            op.name, dtype.name, context.rank_size, options.npus, options.iters, options.warmup_iters,
            options.block_dim, options.gate ? 1 : 0);
    }
    if (op.max_rank_num != 0 && static_cast<uint64_t>(context.rank_size) > op.max_rank_num) {
        std::fprintf(stderr, "%s supports at most %u ranks, current rank_size is %d.\n", op.name, op.max_rank_num,
            context.rank_size);
        return -1;
    }

    bool print_header = true;
    uint64_t current = options.min_bytes;
    while (current <= options.max_bytes) {
        const int ret = RunDataSize(context, options, op, dtype, current, print_header);
        const int status = SynchronizeDataSizeStatus(context, ret, current);
        if (status != 0) {
            if (context.rank == 0) {
                std::fprintf(stderr, "%s test failed for %llu bytes, ret=%d.\n", op.name,
                    static_cast<unsigned long long>(current), status);
            }
            return status;
        }
        uint64_t next = 0;
        if (options.step_factor > 1.0) {
            const long double candidate = static_cast<long double>(current) * options.step_factor;
            if (candidate >= std::ldexp(1.0L, 64)) break;
            next = static_cast<uint64_t>(candidate);
        } else {
            if (current > std::numeric_limits<uint64_t>::max() - options.step_bytes) break;
            next = current + options.step_bytes;
        }
        if (next <= current) break;
        current = next;
    }
    return 0;
}

std::vector<int> ParseVisibleDevices(const char *text)
{
    std::vector<int> devices;
    if (text == nullptr || *text == '\0') return devices;
    std::string value(text);
    size_t begin = 0;
    while (begin <= value.size()) {
        const size_t end = value.find(',', begin);
        const std::string token = value.substr(begin, end == std::string::npos ? std::string::npos : end - begin);
        int device = -1;
        if (!ParseInt(token.c_str(), device) || device < 0) {
            devices.clear();
            return devices;
        }
        devices.push_back(device);
        if (end == std::string::npos) break;
        begin = end + 1;
    }
    std::sort(devices.begin(), devices.end());
    return devices;
}

}  // namespace mc2_ccu_direct_bench

using namespace mc2_ccu_direct_bench;

int main(int argc, char **argv)
{
    setlinebuf(stdout);
    MPI_Init(&argc, &argv);

    RuntimeContext context;
    MPI_Comm_rank(MPI_COMM_WORLD, &context.rank);
    MPI_Comm_size(MPI_COMM_WORLD, &context.rank_size);

    const OpDescriptor &op = CurrentOp();
    Options options;
    const ParseResult parse_result = ParseOptions(argc, argv, options);
    if (parse_result != ParseResult::OK) {
        MPI_Finalize();
        return parse_result == ParseResult::HELP ? 0 : 1;
    }

    uint32_t device_count = 0;
    aclError ret = aclrtGetDeviceCount(&device_count);
    if (ret != ACL_SUCCESS || !ValidateOptions(options, static_cast<int>(device_count), op)) {
        if (ret != ACL_SUCCESS) std::fprintf(stderr, "aclrtGetDeviceCount failed, ret=%d\n", ret);
        MPI_Finalize();
        return 1;
    }
    AlignOptionsLikeHccl(options, op, context.rank_size);
    const char *visible_text = std::getenv("HCCL_TEST_USE_DEVS");
    const std::vector<int> visible_devices = ParseVisibleDevices(visible_text);
    if (visible_text != nullptr && visible_devices.empty()) {
        std::fprintf(stderr, "HCCL_TEST_USE_DEVS is invalid.\n");
        MPI_Finalize();
        return 1;
    }
    if (!visible_devices.empty() && visible_devices.back() >= static_cast<int>(device_count)) {
        std::fprintf(stderr, "HCCL_TEST_USE_DEVS contains device %d, but device count is %u.\n",
            visible_devices.back(), device_count);
        MPI_Finalize();
        return 1;
    }
    context.device_id = visible_devices.empty() ? context.rank % options.npus :
        visible_devices[static_cast<size_t>(context.rank) % visible_devices.size()];

    if (context.rank == 0) PrintBanner(op);
    const char *retry = std::getenv("HCCL_OP_RETRY_ENABLE");
    if (retry == nullptr) setenv("HCCL_OP_RETRY_ENABLE", "L0:0, L1:0, L2:0", 1);

    ProfileState profile;
    bool acl_initialized = false;
    bool device_set = false;
    int exit_code = 1;

    ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        std::fprintf(stderr, "aclInit failed, rank=%d, ret=%d\n", context.rank, ret);
        goto cleanup;
    }
    acl_initialized = true;
    ret = aclrtSetDevice(context.device_id);
    if (ret != ACL_SUCCESS) {
        std::fprintf(stderr, "aclrtSetDevice failed, rank=%d, device=%d, ret=%d\n", context.rank, context.device_id,
            ret);
        goto cleanup;
    }
    device_set = true;
    // CCU direct has no host-launched AICPU server stream. The AICore client
    // stream is both the ordering stream and the Event timing stream.
    ret = aclrtCreateStream(&context.aicore_stream);
    if (ret != ACL_SUCCESS) {
        std::fprintf(stderr, "aclrtCreateStream(aicore) failed, rank=%d, ret=%d\n", context.rank, ret);
        goto cleanup;
    }
    ret = aclrtCreateStream(&context.control_stream);
    if (ret != ACL_SUCCESS) {
        std::fprintf(stderr, "aclrtCreateStream(control) failed, rank=%d, ret=%d\n", context.rank, ret);
        goto cleanup;
    }
    if (options.gate) {
        ret = aclrtCreateNotify(&context.aicore_gate, ACL_NOTIFY_DEFAULT);
        if (ret != ACL_SUCCESS) {
            std::fprintf(stderr, "aclrtCreateNotify(client) failed, rank=%d, ret=%d\n", context.rank, ret);
            goto cleanup;
        }
    }
    ret = aclrtCreateEvent(&context.start_event);
    if (ret != ACL_SUCCESS) {
        std::fprintf(stderr, "aclrtCreateEvent(start) failed, rank=%d, ret=%d\n", context.rank, ret);
        goto cleanup;
    }
    ret = aclrtCreateEvent(&context.end_event);
    if (ret != ACL_SUCCESS) {
        std::fprintf(stderr, "aclrtCreateEvent(end) failed, rank=%d, ret=%d\n", context.rank, ret);
        goto cleanup;
    }
    if (StartProfiling(context.device_id, profile) != 0) goto cleanup;
    if (InitCommunicator(context) != 0) goto cleanup;

    {
        const DTypeInfo *dtype = FindDType(options.datatype);
        if (dtype == nullptr) goto cleanup;
        exit_code = RunAllDataSizes(context, options, op, *dtype) == 0 ? 0 : 1;
    }

cleanup:
    if (context.comm != nullptr) HcclCommDestroy(context.comm);
    StopProfiling(profile);
    if (context.start_event != nullptr) aclrtDestroyEvent(context.start_event);
    if (context.end_event != nullptr) aclrtDestroyEvent(context.end_event);
    if (context.aicore_stream != nullptr) aclrtDestroyStreamForce(context.aicore_stream);
    if (context.control_stream != nullptr) aclrtDestroyStreamForce(context.control_stream);
    if (context.aicore_gate != nullptr) aclrtDestroyNotify(context.aicore_gate);
    if (device_set) aclrtResetDevice(context.device_id);
    if (acl_initialized) aclFinalize();
    MPI_Finalize();
    return exit_code;
}
