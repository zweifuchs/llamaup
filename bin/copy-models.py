#!/usr/bin/env python3
"""Copy local model files to the remote model directory via rsync."""

from __future__ import annotations

import argparse
import fnmatch
import os
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = Path(os.environ.get("LLAMAUP_CONFIG_DIR", ROOT / "config")).expanduser()
DEFAULT_CONFIG = CONFIG_DIR / "copy.toml"


def die(message: str, code: int = 1) -> None:
    print(f"Error: {message}", file=sys.stderr)
    raise SystemExit(code)


def load_config(path: Path) -> dict:
    try:
        with path.open("rb") as f:
            data = tomllib.load(f)
    except OSError as exc:
        die(f"could not read {path}: {exc}")
    except tomllib.TOMLDecodeError as exc:
        die(f"invalid TOML in {path}: {exc}")

    local = data.get("local", {})
    remote = data.get("remote", {})
    if not isinstance(local, dict):
        die("[local] must be a table")
    if not isinstance(remote, dict):
        die("[remote] must be a table")

    local_dir = local.get("dir", "models")
    host = remote.get("host")
    remote_dir = remote.get("dir")

    if not isinstance(local_dir, str) or not local_dir:
        die("local.dir must be set")
    if not isinstance(host, str) or not host:
        die("remote.host must be set")
    if not isinstance(remote_dir, str) or not remote_dir:
        die("remote.dir must be set")

    local_path = Path(local_dir).expanduser()
    if not local_path.is_absolute():
        local_path = ROOT / local_path

    return {"local_dir": local_path, "host": host, "remote_dir": remote_dir}


def local_files(local_dir: Path) -> list[str]:
    if not local_dir.is_dir():
        die(f"local model directory does not exist: {local_dir}")

    files = sorted(path.name for path in local_dir.iterdir() if path.is_file())
    if not files:
        die(f"no model files found in {local_dir}")
    return files


def has_glob_chars(value: str) -> bool:
    return any(char in value for char in "*?[")


def select_from_arg(arg: str, files: list[str], local_dir: Path) -> list[str]:
    name = Path(arg).name
    if has_glob_chars(name):
        matches = [item for item in files if fnmatch.fnmatchcase(item, name)]
        if not matches:
            die(f"pattern matched no models in {local_dir}: {name}")
        return matches

    if name not in files:
        die(f"model not found in {local_dir}: {name}")
    return [name]


def interactive_selection(files: list[str], local_dir: Path) -> list[str]:
    print(f"Local models in {local_dir}:")
    print()
    for index, name in enumerate(files, start=1):
        print(f"{index:3d}  {name}")
    print()

    try:
        answer = input("Enter numbers, ranges, or names to copy (example: 1 3-5 model.gguf): ")
    except EOFError:
        return []
    if not answer.strip():
        die("nothing selected")

    selected: list[str] = []
    for token in answer.split():
        if "-" in token and token.replace("-", "").isdigit():
            start_text, end_text = token.split("-", 1)
            start = int(start_text)
            end = int(end_text)
            if start > end:
                die(f"invalid range: {token}")
            for number in range(start, end + 1):
                if number < 1 or number > len(files):
                    die(f"selection out of range: {number}")
                selected.append(files[number - 1])
        elif token.isdigit():
            number = int(token)
            if number < 1 or number > len(files):
                die(f"selection out of range: {token}")
            selected.append(files[number - 1])
        else:
            selected.extend(select_from_arg(token, files, local_dir))

    return selected


def unique(values: list[str]) -> list[str]:
    seen = set()
    result = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def human_bytes(nbytes: int) -> str:
    """Format bytes into a human-readable string (e.g. 5.4G, 168M)."""
    thresholds = [
        (1024**4, "T"),
        (1024**3, "G"),
        (1024**2, "M"),
        (1024, "K"),
    ]
    for divisor, unit in thresholds:
        if abs(nbytes) >= divisor:
            return f"{nbytes / divisor:.1f}{unit}"
    return f"{nbytes}B"


def get_remote_available_bytes(host: str, remote_dir: str) -> int:
    """Return available bytes on the remote filesystem via SSH."""
    result = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, f"df -B1 --output=avail {remote_dir}"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        die(f"cannot check remote disk space on {host}: {result.stderr.strip()}")
    lines = result.stdout.strip().splitlines()
    # Last line is the numeric value (first line is header "Available")
    if len(lines) < 2:
        die(f"unexpected df output from {host}")
    try:
        return int(lines[-1].strip())
    except ValueError:
        die(f"cannot parse available bytes from df output: {lines[-1]!r}")


def total_local_size(local_dir: Path, selected: list[str]) -> int:
    """Sum up sizes of selected local files."""
    total = 0
    for name in selected:
        path = local_dir / name
        if path.is_file():
            total += path.stat().st_size
        else:
            print(f"Warning: local file not found, skipping size calc: {path}")
    return total


def check_space(local_dir: Path, host: str, remote_dir: str, selected: list[str], force: bool) -> None:
    """Check remote disk space before copying. Die if insufficient."""
    needed = total_local_size(local_dir, selected)
    available = get_remote_available_bytes(host, remote_dir)

    # With --ignore-existing (no force), rsync skips files that already exist remotely.
    # We can't easily know which ones, so we report total local size as a conservative estimate.
    note = " (conservative — remote files that already exist won't be re-transferred)" if not force else ""
    print(f"Local size to transfer: {human_bytes(needed)}{note}")
    print(f"Remote space available: {human_bytes(available)}")

    if needed > available:
        missing = needed - available
        die(
            f"not enough space on {host}. Need {human_bytes(needed)}, "
            f"only {human_bytes(available)} free (short by {human_bytes(missing)})"
        )
    print()


def report_remote_space(host: str, remote_dir: str) -> None:
    """Print remaining free space on the remote after copying."""
    available = get_remote_available_bytes(host, remote_dir)
    print(f"Remote space remaining: {human_bytes(available)}")


def print_plan(local_dir: Path, host: str, remote_dir: str, selected: list[str], force: bool, dry_run: bool) -> None:
    print(f"Source: {local_dir}")
    print(f"Target: {host}:{remote_dir}")
    if dry_run:
        print("Mode: dry run")
    elif force:
        print("Mode: force copy, overwriting remote files")
    else:
        print("Mode: copy missing remote files only")
    print()
    print("Models:")
    for name in selected:
        print(f"  {name}")
    print()


def run_rsync(local_dir: Path, host: str, remote_dir: str, selected: list[str], force: bool, dry_run: bool) -> int:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8") as f:
        for name in selected:
            f.write(f"{name}\n")
        f.flush()

        cmd = [
            "ionice",
            "-c2",
            "-n7",
            "rsync",
            "-avh",
            "--progress",
            f"--files-from={f.name}",
        ]
        if not force:
            cmd.append("--ignore-existing")
        if dry_run:
            cmd.append("--dry-run")
        cmd.extend([f"{local_dir}/", f"{host}:{remote_dir}/"])

        proc = subprocess.run(cmd)
        return proc.returncode


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Copy local model files to the remote model directory.")
    parser.add_argument("models", nargs="*", help="Model basenames or quoted glob patterns, for example '*.gguf'")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help=f"Copy config TOML (default: {DEFAULT_CONFIG})")
    parser.add_argument("--local-dir", type=Path, help="Override local model directory")
    parser.add_argument("-i", "--interactive", action="store_true", help="Choose models from the local model directory")
    parser.add_argument("--force-copy", "--froce-copy", dest="force_copy", action="store_true", help="Overwrite remote files")
    parser.add_argument("--dry-run", action="store_true", help="Print what rsync would do without copying")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    local_dir = args.local_dir.expanduser() if args.local_dir else cfg["local_dir"]
    files = local_files(local_dir)

    if args.interactive:
        selected = interactive_selection(files, local_dir)
    elif args.models:
        selected = []
        for model in args.models:
            selected.extend(select_from_arg(model, files, local_dir))
    else:
        selected = files

    selected = unique(selected)
    if not selected:
        die("no models selected")

    print_plan(local_dir, cfg["host"], cfg["remote_dir"], selected, args.force_copy, args.dry_run)

    # Pre-copy space check
    check_space(local_dir, cfg["host"], cfg["remote_dir"], selected, args.force_copy)

    sys.stdout.flush()
    rc = run_rsync(local_dir, cfg["host"], cfg["remote_dir"], selected, args.force_copy, args.dry_run)
    if rc == 0 and not args.dry_run:
        report_remote_space(cfg["host"], cfg["remote_dir"])
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
