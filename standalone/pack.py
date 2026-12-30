"""Export an offline A5 upload bundle directly from the benchmark checkout."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
VENDOR = REPO / "vendor"
sys.path.insert(0, str(REPO / "remote"))
from p0_stage import REV, instrument

ROOT = "a5-calibration"
NLOHMANN = "shmem/3rdparty/json/single_include/nlohmann/json.hpp"
SOURCES = (("hccl_api_test", "source/"), ("asc-comm", ""), ("shmem", "shmem/"))
INSTRUMENTED = {"source/src/hccl_api_test.cc", "source/mc2_ccu_direct_bench/src/mc2_ccu_direct_bench.cc"}


def check(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return data


def package(output):
    lock = json.loads((VENDOR / "revisions.json").read_text(encoding="utf-8"))
    if lock["sources"]["hccl_api_test"] != REV:
        raise ValueError("Sampling patch and vendored hccl_api_test revisions differ")
    mpi_name = f'mpich-{lock["mpich"]["version"]}.tar.gz'
    mpi = check(VENDOR / mpi_name, lock["mpich"]["sha256"])
    check(VENDOR / NLOHMANN, lock["nlohmann_json"]["sha256"])
    output.parent.mkdir(parents=True, exist_ok=True)
    hashes = {}

    with tarfile.open(output, "x:gz", compresslevel=5) as archive:
        def add(path, data, executable=False):
            if path in hashes:
                raise ValueError(f"Duplicate package path: {path}")
            info = tarfile.TarInfo(f"{ROOT}/{path}")
            info.mode = 0o755 if executable else 0o644
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
            hashes[path] = hashlib.sha256(data).hexdigest()

        def add_file(file, path=None):
            content = file.read_bytes().replace(b"\r\n", b"\n")
            add(path or file.name, content, file.suffix == ".sh")

        for upstream, prefix in SOURCES:
            base = VENDOR / upstream
            for file in sorted(base.rglob("*")):
                if not file.is_file():
                    continue
                path = prefix + file.relative_to(base).as_posix()
                content = file.read_bytes()
                if file.suffix == ".sh":
                    content = content.replace(b"\r\n", b"\n")
                if path in INSTRUMENTED:
                    content = instrument(content.decode("utf-8"), "mc2_ccu" in path).encode("utf-8")
                    add_file(REPO / "remote/p0_rank.h", path.rsplit("/", 1)[0] + "/p0_rank.h")
                add(path, content, file.suffix == ".sh")

        add("source/source.commit", (REV + "\n").encode())
        add(f"vendor/{mpi_name}", mpi)
        add_file(VENDOR / "revisions.json")
        for name in ("run.sh", "backend.sh", "suite.py", "matrix.py", "README.md"):
            add_file(HERE / name)
        for name in ("p0.py", "p0_runner.py"):
            add_file(REPO / "bench" / name)
        for name in ("p1_mte.py", "p1_pipeline.py"):
            add_file(REPO / "remote" / name)
        for plan in sorted((REPO / "plans").glob("*.csv")):
            add_file(plan, f"plans/{plan.name}")
        manifest = "\n".join(f"{digest}  {path}" for path, digest in sorted(hashes.items()))
        add("SHA256SUMS", (manifest + "\n").encode())

    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_name(output.name + ".sha256").write_text(f"{digest}  {output.name}\n", encoding="ascii")
    print(f"{output}  {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    package(parser.parse_args().output)
