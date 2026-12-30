"""Produce a relocatable source bundle without binaries, results or user configuration."""
from io import BytesIO
from pathlib import Path
import argparse
import tarfile

BASE = Path(__file__).resolve().parents[1]
ASC = BASE/"vendor/asc-comm/examples/aicore"


def pack(output: Path):
    inputs = [BASE/"bench"/f for f in ("p0.py", "p0_runner.py")]
    inputs.extend(BASE/"remote"/f for f in ("p0_build.sh", "p0_env.sh", "p0_rank.h", "p0_run.sh",
                                            "p0_stage.py", "p1_mte.py", "p1_pipeline.py", "p1_run.sh", "queue_pending.py"))
    inputs.extend(BASE/"plans"/f for f in (
        "09-ccu-alltoall-plan.csv", "10-ccu-startup-plan.csv", "11-aicpu-startup-plan.csv"))
    output.parent.mkdir(parents=True,exist_ok=True)
    with tarfile.open(output, "x:gz") as archive:
        for path in inputs:
            content = path.read_bytes().replace(b"\r\n", b"\n")
            entry = tarfile.TarInfo(path.name)
            entry.size = len(content)
            archive.addfile(entry, BytesIO(content))
        for path in sorted(ASC.rglob("*")):
            if path.is_file():
                archive.add(path, arcname=path.relative_to(ASC.parents[1]).as_posix(), recursive=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    pack(p.parse_args().output)
