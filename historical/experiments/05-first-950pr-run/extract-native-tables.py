"""Extract the printed four-rank native tables without merging their timing windows."""
import argparse
import csv
import re
from pathlib import Path

SCORES = (
    ("aveg_time(us)", "hccl_native_mean_us", "cann_hccl_test_native_window"),
    ("mean_time(us)", "device_event_mean_us", "device_acl_event_window"),
)
CASES = ("hccl", "aicpu-ts", "mc2-ccu-direct")
OPS = ("allgather", "allreduce")
SIZE_ROW = re.compile(r"^\s*\d+\s*\|")


def parse(stdout, mode, operator, run_root):
    header = None
    seen = set()
    for line in stdout.read_text(encoding="utf-8", errors="replace").splitlines():
        if "data_size(Bytes)" in line and "check_result" in line:
            header = [cell.strip().rstrip(":") for cell in line.strip().split("|")]
        elif header is not None and SIZE_ROW.match(line):
            cells = [cell.strip() for cell in line.strip().split("|")]
            if len(cells) != len(header):
                raise ValueError(f"Table shape mismatch in {stdout}: {line}")
            native = dict(zip(header, cells))
            size = int(native["data_size(Bytes)"])
            if size in seen:
                raise ValueError(f"Duplicate size {size} in {stdout}")
            seen.add(size)
            column, metric, scope = next(
                definition for definition in SCORES if definition[0] in native
            )
            yield {
                "path": mode,
                "operator": operator,
                "size_bytes": size,
                "native_metric": metric,
                "time_scope": scope,
                "native_mean_us": native[column],
                "native_inlier_mean_us": native.get("内点均值(us)", ""),
                "native_p50_us": native.get("p50_time(us)", ""),
                "native_p95_us": native.get("p95_time(us)", ""),
                "native_alg_bandwidth_gb_s": native["alg_bandwidth(GB/s)"],
                "check_result": native["check_result"],
                "evidence": stdout.relative_to(run_root).as_posix(),
            }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("run_root", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    rows = []
    for mode in CASES:
        for operator in OPS:
            stdout = args.run_root / f"{mode}-{operator}" / "stdout.log"
            if stdout.is_file():
                rows.extend(parse(stdout, mode, operator, args.run_root))
    if not rows:
        raise SystemExit("No native measurement rows found.")
    with args.output.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} native rows written to {args.output}")


if __name__ == "__main__":
    main()
