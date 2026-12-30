import argparse
import hashlib
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import tarfile

cli = argparse.ArgumentParser()
cli.add_argument("archive_id")
cli.add_argument("remote_entries", nargs="+")
args = cli.parse_args()
assert re.fullmatch(r"[a-zA-Z0-9_-]+", args.archive_id)
assert all(re.fullmatch(r"[A-Za-z0-9_./-]+", entry) and
           not entry.startswith(("/", "-")) and ".." not in entry.split("/")
           for entry in args.remote_entries)
dest = pathlib.Path(__file__).resolve().parent / "raw" / args.archive_id
dest.mkdir(parents=True, exist_ok=False)
host = "benchmark@example.invalid"
run = "/tmp/fusion-bench-950pr.eVGO1n"
ssh = ["ssh", "-T", "-F", "none", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
       "-o", "StrictHostKeyChecking=yes", "-i", str(pathlib.Path.home() / ".ssh/id_ed25519"), host]
marker = b"FUSION_BENCH_ARCHIVE_START\n"
entries = " ".join(shlex.quote(x) for x in args.remote_entries)
remote = f"cd {run} && printf 'FUSION_BENCH_ARCHIVE_START\\n' && tar -czf - -- {entries}"
archive = dest / "raw.tar.gz"
with (dest / "transfer.log").open("wb") as log, archive.open("wb") as out:
    process = subprocess.Popen([*ssh, remote], stdout=subprocess.PIPE, stderr=log)
    try:
        for line in iter(process.stdout.readline, b""):
            if line == marker:
                break
            log.write(line)
        else:
            raise RuntimeError("Remote archive preamble missing")
        shutil.copyfileobj(process.stdout, out, length=1024 * 1024)
    finally:
        process.stdout.close()
    code = process.wait()
    if code:
        raise SystemExit(code)
with tarfile.open(archive, "r:gz") as source:
    extract_target = chr(92) * 2 + '?' + chr(92) + str(dest) if os.name == 'nt' else dest
    source.extractall(extract_target, filter='data')
print(f"{dest}  bytes={archive.stat().st_size}")
with archive.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
(dest / "sha256.txt").write_text(f"{digest}  raw.tar.gz\n", encoding="ascii")
