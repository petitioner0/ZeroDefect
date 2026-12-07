"""Keep a single local fallback checkpoint from an SSH training run."""

import argparse
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path, PurePosixPath
from tempfile import mkstemp
from time import sleep


MILLION = 1_000_000
SNAPSHOT = re.compile(r"(snapshot-([0-9]+)\.pt) ([0-9]+)")
DESTINATION = Path(__file__).resolve().parents[2] / "out" / "checkpoints" / "remote-fallback.pt"


def latest_snapshot(ssh: list[str], directory: PurePosixPath) -> tuple[int, str, int] | None:
    folder = shlex.quote(str(directory))
    command = f"if [ -d {folder} ]; then LC_ALL=C find {folder} -maxdepth 1 -type f -printf '%f %s\\n'; fi"
    result = subprocess.run([*ssh, command], check=True, capture_output=True, text=True, encoding="utf-8")
    eligible = []
    for line in result.stdout.splitlines():
        match = SNAPSHOT.fullmatch(line)
        if match is None:
            continue
        name, threshold, length = match.groups()
        step, size = int(threshold), int(length)
        if step > 0 and step % MILLION == 0 and size > 0:
            eligible.append((step, name, size))
    return max(eligible, default=None)


def pull_snapshot(ssh: list[str], source: PurePosixPath, size: int, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, filename = mkstemp(dir=destination.parent, prefix=".remote-fallback-")
    pending = Path(filename)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            subprocess.run([*ssh, f"cat -- {shlex.quote(str(source))}"], check=True, stdout=stream,
                           stderr=subprocess.PIPE)
        if pending.stat().st_size != size:
            raise OSError(f"Incomplete transfer for {source}")
        pending.replace(destination)
    finally:
        pending.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", help="Verified SSH destination or an SSH config alias")
    parser.add_argument("snapshot_dir", type=PurePosixPath, help="Remote absolute path to snapshots/")
    parser.add_argument("--identity", type=Path, help="SSH private key")
    parser.add_argument("--port", type=int, help="SSH port")
    parser.add_argument("--watch", action="store_true", help="Check for a new snapshot every 60 seconds")
    args = parser.parse_args()
    if not args.snapshot_dir.is_absolute():
        parser.error("snapshot_dir must be an absolute path on the training server")

    ssh = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=10",
           "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=2"]
    if args.identity is not None:
        ssh.extend(("-o", "IdentitiesOnly=yes", "-i", str(args.identity.expanduser())))
    if args.port is not None:
        ssh.extend(("-p", str(args.port)))
    ssh.extend(("--", args.host))

    previous = None
    while True:
        try:
            snapshot = latest_snapshot(ssh, args.snapshot_dir)
            if snapshot is not None and snapshot != previous:
                step, name, size = snapshot
                pull_snapshot(ssh, args.snapshot_dir / name, size, DESTINATION)
                previous = snapshot
                print(f"{step:,} steps: {args.host}:{name} -> {DESTINATION}", flush=True)
            elif snapshot is None and not args.watch:
                print("No completed million-step snapshot is available.")
        except (OSError, subprocess.CalledProcessError) as error:
            detail = error.stderr if isinstance(error, subprocess.CalledProcessError) else None
            if isinstance(detail, bytes):
                detail = detail.decode(errors="replace")
            print((detail or str(error)).strip(), file=sys.stderr, flush=True)
            if not args.watch:
                return 1
        if not args.watch:
            return 0
        sleep(60)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
