import io
import pathlib
import subprocess
import tarfile

workspace = pathlib.Path(__file__).resolve().parents[3]
package = workspace / "bench" / "bench"
assert (package / "__main__.py").is_file(), package
archive = io.BytesIO()
with tarfile.open(fileobj=archive, mode="w:gz") as output:
    for path in sorted(package.rglob("*.py")):
        output.add(path, arcname=str(path.relative_to(package.parent)).replace("\\", "/"))
run = "/tmp/fusion-bench-950pr.eVGO1n"
ssh = ["ssh", "-T", "-F", "none", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
       "-o", "StrictHostKeyChecking=yes", "-i", str(pathlib.Path.home() / ".ssh/id_ed25519"),
       "benchmark@example.invalid"]
subprocess.run(
    [*ssh, f"mkdir {run}/orchestrator && tar xzf - -C {run}/orchestrator"],
    input=archive.getvalue(), check=True)
