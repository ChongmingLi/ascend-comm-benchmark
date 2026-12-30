#pragma once
#include <acl/acl_rt.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Check the runtime mapping before opening a device, including non-contiguous pairs.
static int p0_physical = -1;
static bool P0Mapping(int rank, int ranks, int logical, unsigned count)
{
    const char *ids = std::getenv("ASCEND_RT_VISIBLE_DEVICES");
    if (!ids || ranks < 2 || ranks > 8 || rank < 0 || rank >= ranks ||
        count != static_cast<unsigned>(ranks) || logical != rank ||
        std::strlen(ids) != static_cast<size_t>(2 * ranks - 1)) return false;
    unsigned mask = 0;
    for (int i = 0; i < ranks; ++i) {
        int id = ids[2*i] - '0';
        if (id < 0 || id > 7 || (i && ids[2*i-1] != ',') || (mask & (1u << id))) return false;
        mask |= 1u << id;
        int32_t actual = -1;
        if (aclrtGetPhyDevIdByLogicDevId(i, &actual) != ACL_SUCCESS || actual != id) return false;
        if (rank == i) p0_physical = actual;
    }
    return true;
}

template<class Context, class Shape>
static void P0Write(const Context& ctx, const Shape& shape, const std::vector<double>& samples)
{
    char name[100];
    std::snprintf(name, sizeof(name), "rank-%d.csv", ctx.rank);
    // One fresh working directory per MPI job. Never append to a previous sample.
    FILE *out = std::fopen(name, "wx");
    if (!out) { std::perror(name); return; }
    std::fprintf(out, "rank,world,logical,physical,request,input,output,payload,iteration,event_us\n");
    for (size_t i = 0; i < samples.size(); ++i) {
        std::fprintf(out, "%d,%d,%d,%d,%llu,%llu,%llu,%llu,%zu,%.17g\n",
            ctx.rank, ctx.rank_size, ctx.device_id, p0_physical,
            static_cast<unsigned long long>(shape.requested_bytes),
            static_cast<unsigned long long>(shape.input_bytes),
            static_cast<unsigned long long>(shape.output_bytes),
            static_cast<unsigned long long>(shape.data_bytes), i, samples[i]);
    }
    if (std::fclose(out)) std::perror(name);
}
