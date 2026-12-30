"""Create a private source tree from the reviewed commit. Never edit upstream."""
import io
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

REV = "c4163a3c577e267ba61426004b316ec167b6b057"


def instrument(src, ccu):
    def edit(old, new, n=1):
        nonlocal src
        if src.count(old) != n:
            raise ValueError(f"source mismatch: {old}")
        src = src.replace(old, new)

    anchor = 'ret = aclrtSetDevice(context.device_id);'
    edit(anchor, '''if (!P0Mapping(context.rank, context.rank_size, context.device_id, device_count)) {
        std::fprintf(stderr, "P0 physical mapping rejected: rank=%d count=%u\\n", context.rank, device_count);
        MPI_Abort(MPI_COMM_WORLD, 91);
        return 91;
    }
    ''' + anchor)
    iters = "options.iters" if ccu else "options->iters"
    anchor = "std::vector<double> root_rank_time_us;"
    edit(anchor, f"std::vector<double> p0_samples(static_cast<size_t>({iters}));\n    " + anchor)
    anchor = "rank_spread_us[static_cast<size_t>(iteration)] = max_time_us - min_time_us;"
    edit(anchor, anchor + "\n        p0_samples[static_cast<size_t>(iteration)] = local_time_us;", 1 if ccu else 2)
    anchor = "ret = PrintExecutionTime(" if ccu else "ret = print_execution_time("
    args = "context, shape" if ccu else "*context, case_shape"
    edit(anchor, f"P0Write({args}, p0_samples);\n    " + anchor)
    return '#include "p0_rank.h"\n' + src


def stage(repo, dest):
    data = subprocess.check_output(["git", "-C", repo, "archive", REV, "Makefile", "common",
                                    "scripts", "opbase_test", "src", "mc2_ccu_direct_bench"])
    dest.mkdir()
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        for member in archive:
            if member.isfile() and (dest/member.name).resolve().is_relative_to(dest.resolve()):
                path = dest/member.name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(archive.extractfile(member).read())
                path.chmod(member.mode & 0o755)
    for ccu, name in [(True, "mc2_ccu_direct_bench/src/mc2_ccu_direct_bench.cc"),
                      (False, "src/hccl_api_test.cc")]:
        path = dest/name
        path.write_text(instrument(path.read_text(encoding="utf-8"), ccu), encoding="utf-8")
        shutil.copyfile(Path(__file__).with_name("p0_rank.h"), path.with_name("p0_rank.h"))
    (dest/"source.commit").write_text(REV + "\n")


if __name__ == "__main__":
    stage(sys.argv[1], Path(sys.argv[2]))
