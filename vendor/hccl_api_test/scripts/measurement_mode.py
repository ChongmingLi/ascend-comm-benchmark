"""Build/collection provenance for delayed-Commit AICPU diagnostics."""
import argparse
import json
from pathlib import Path

FILENAME = "measurement_mode.json"
MODES = {"normal": 0, "comm_only": 5000000}


def read_package(path):
    values = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line or "=" not in line:
            raise ValueError(f"invalid package marker: {path}")
        key, value = line.split("=", 1)
        if key in values or not value:
            raise ValueError(f"invalid package field: {key}")
        values[key] = value
    return values


def validate_package(path, mode):
    path = Path(path)
    if not path.exists():
        if mode == "comm_only":
            raise ValueError("comm-only requires an installed package marker")
        return {}
    values = read_package(path)
    if values.get("package") != "hccl_api_test" or values.get("mode") != "aicpu_ts":
        raise ValueError("package marker is not an AICPU hccl_api_test package")
    actual = values.get("measurement_mode", "normal")
    delay = values.get("commit_delay_nops", "0")
    if ("measurement_mode" in values) != ("commit_delay_nops" in values):
        raise ValueError("incomplete measurement mode package marker")
    if actual != mode or delay != str(MODES[mode]):
        raise ValueError(f"package mode mismatch: installed={actual}/{delay}, requested={mode}/{MODES[mode]}")
    return values


def read_metadata(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    mode = data.get("measurement_mode")
    if mode not in MODES or data.get("commit_delay_nops") != MODES[mode]:
        raise ValueError(f"invalid measurement metadata: {path}")
    return mode


def profile_mode(path):
    # Resolve a multi-root no-copy view back to the original archive.
    path = Path(path).resolve()
    modes = set()
    for parent in (path, *path.parents):
        marker = parent / FILENAME
        if marker.is_file():
            modes.add(read_metadata(marker))
    if len(modes) > 1:
        raise ValueError(f"conflicting measurement metadata above {path}")
    return next(iter(modes), "normal")


def ensure_output_mode(directory, mode):
    directory = Path(directory)
    marker = directory / FILENAME
    if marker.exists():
        if read_metadata(marker) != mode:
            raise ValueError("cannot append different API measurement modes to the same output")
    elif mode != "normal" and any(directory.glob("*.csv")):
        raise ValueError("cannot append comm-only data to an unmarked historical output")
    directory.mkdir(parents=True, exist_ok=True)
    temporary = marker.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({"measurement_mode": mode, "commit_delay_nops": MODES[mode]}, indent=2) + "\n", encoding="utf-8")
    temporary.replace(marker)


def mask_row(headers, row, mode):
    row = list(row)
    if mode == "comm_only":
        for field in ("api展开耗时(us)", "api kernel耗时(us)"):
            index = headers.index(field)
            # Missing/invalid samples must remain missing, never disguised as valid NA.
            if row[index] not in (None, ""):
                row[index] = "NA"
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "archive"))
    parser.add_argument("marker", type=Path)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        package = validate_package(args.marker, args.mode)
        if args.action == "archive":
            if args.output is None:
                raise ValueError("archive requires --output")
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / FILENAME).write_text(json.dumps({
                "measurement_mode": args.mode,
                "commit_delay_nops": MODES[args.mode],
                "package_marker": package,
            }, indent=2) + "\n", encoding="utf-8")
    except (ValueError, OSError) as exc:
        parser.exit(2, f"measurement mode error: {exc}\n")


if __name__ == "__main__":
    main()
