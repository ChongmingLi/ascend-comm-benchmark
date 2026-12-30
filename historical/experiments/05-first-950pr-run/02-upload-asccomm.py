import os
import pathlib
import subprocess
import sys

root = pathlib.Path("asc-comm")
run = "/tmp/fusion-bench-950pr.eVGO1n"
address = "benchmark@example.invalid"
ssh = ["ssh", "-F", "none", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
       "-o", "StrictHostKeyChecking=yes", "-i", str(pathlib.Path.home() / ".ssh/id_ed25519"), address]
commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
print("asc-comm HEAD:", commit, flush=True)
archive = subprocess.Popen(["git", "-C", str(root), "archive", "--format=tar.gz", commit], stdout=subprocess.PIPE)
try:
    transfer = subprocess.run(ssh + [f"set -e; mkdir {run}/asc-comm; tar xzf - -C {run}/asc-comm"], stdin=archive.stdout)
finally:
    archive.stdout.close()
archive_status = archive.wait()
if archive_status or transfer.returncode:
    sys.exit(archive_status or transfer.returncode)
