# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Legacy-launcher node recognition and PR733 physical-node identity checks."""

import argparse
import json
from pathlib import Path
import shutil
import shlex
import socket
import subprocess
import sys


def addresses(name):
    try:
        return {item[4][0].split("%", 1)[0] for item in socket.getaddrinfo(name, None)}
    except OSError:
        return set()


def interface_addresses():
    executable = shutil.which("ip")
    if executable is None:
        return set()
    try:
        result = subprocess.run(
            [executable, "-j", "address", "show"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )
        interfaces = json.loads(result.stdout)
        return {
            value["local"].split("%", 1)[0]
            for interface in interfaces
            if isinstance(interface, dict)
            for value in interface.get("addr_info", [])
            if isinstance(value, dict) and isinstance(value.get("local"), str)
        }
    except (OSError, ValueError, TypeError, subprocess.SubprocessError):
        return set()


def is_local_host(name):
    key = name.rstrip(".").casefold()
    names = {"localhost", socket.gethostname(), socket.getfqdn()}
    if key in {value.rstrip(".").casefold() for value in names}:
        return True
    remote = addresses(name)
    local = {"127.0.0.1", "::1"}
    for value in names:
        local.update(addresses(value))
    if remote & (local | interface_addresses()):
        return True
    for family in (socket.AF_INET, socket.AF_INET6):
        try:
            with socket.socket(family, socket.SOCK_DGRAM) as handle:
                handle.connect(
                    (name, 9) if family == socket.AF_INET else (name, 9, 0, 0)
                )
                if handle.getsockname()[0].split("%", 1)[0] in remote:
                    return True
        except OSError:
            pass
    return False


IDENTITY = """import json, socket
from pathlib import Path
print(json.dumps(dict(hostname=socket.gethostname(),
    boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())))
"""


def preflight(hosts, user, output):
    identities = []
    for index, host in enumerate(hosts):
        command = (
            [sys.executable, "-c", IDENTITY]
            if index == 0
            else [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                f"{user}@{host}",
                "python3 -c " + shlex.quote(IDENTITY),
            ]
        )
        result = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        identity = json.loads(result.stdout)
        boot = identity.get("boot_id")
        if not isinstance(boot, str) or not boot or "," in boot:
            raise ValueError(f"missing physical-node boot ID for {host}")
        if any(item["boot_id"] == boot for item in identities):
            raise ValueError(
                f"hostfile entries identify the same physical node: {host}"
            )
        identities.append(dict(identity, endpoint=host, node_index=index))
    Path(output).write_text(json.dumps(identities, indent=2) + "\n")
    return ",".join(value["boot_id"] for value in identities)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("is-local", "preflight"))
    parser.add_argument("hosts", nargs="+")
    parser.add_argument("--user", default="root")
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.action == "is-local":
        raise SystemExit(0 if is_local_host(args.hosts[0]) else 1)
    print(preflight(args.hosts, args.user, args.output))


if __name__ == "__main__":
    main()
