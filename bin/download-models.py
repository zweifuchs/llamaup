#!/usr/bin/env python3
"""Download model files directly on the remote host via SSH."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import tomllib
import urllib.error
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = Path(os.environ.get("LLAMAUP_CONFIG_DIR", ROOT / "config")).expanduser()
DEFAULT_CONFIG = CONFIG_DIR / "download.toml"


def die(message: str, code: int = 1) -> None:
    print(f"Error: {message}", file=sys.stderr)
    raise SystemExit(code)


def format_size(size: int | None) -> str:
    if size is None:
        return "unknown"

    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    value = float(size)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.1f} {unit}"
        value /= 1024

    return f"{size} B"


def load_config(path: Path) -> dict:
    try:
        with path.open("rb") as f:
            data = tomllib.load(f)
    except OSError as exc:
        die(f"could not read {path}: {exc}")
    except tomllib.TOMLDecodeError as exc:
        die(f"invalid TOML in {path}: {exc}")

    remote = data.get("remote", {})
    files = data.get("files", [])
    if not isinstance(remote, dict):
        die("[remote] must be a table")
    if not isinstance(files, list):
        die("[[files]] entries are required")

    host = remote.get("host")
    model_dir = remote.get("dir")
    if not isinstance(host, str) or not host:
        die("remote.host must be set")
    if not isinstance(model_dir, str) or not model_dir:
        die("remote.dir must be set")

    for index, item in enumerate(files, start=1):
        if not isinstance(item, dict):
            die(f"files entry {index} must be a table")
        if not isinstance(item.get("name"), str) or not item["name"]:
            die(f"files entry {index} must set name")
        if "/" in item["name"]:
            die(f"files entry {index} name must be a basename, not a path")
        if not isinstance(item.get("url"), str) or not item["url"]:
            die(f"files entry {index} must set url")

    return {"host": host, "dir": model_dir, "files": files}


def content_length(url: str) -> int | None:
    request = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            length = response.headers.get("Content-Length")
    except (OSError, urllib.error.URLError, urllib.error.HTTPError):
        return None

    if not length:
        return None
    try:
        return int(length)
    except ValueError:
        return None


def add_expected_sizes(files: list[dict]) -> list[dict]:
    sized = []
    for item in files:
        item = dict(item)
        item["expected_size"] = content_length(item["url"])
        sized.append(item)
    return sized


def remote_status_script(model_dir: str, files: list[dict]) -> str:
    lines = [
        "set -euo pipefail",
        f"cd {shlex.quote(model_dir)}",
    ]

    for item in files:
        name = item["name"]
        lines.extend(
            [
                f"name={shlex.quote(name)}",
                'if [ -e "$name" ]; then',
                '  size=$(stat -c %s -- "$name")',
                '  printf "remote-size\\t%s\\t%s\\n" "$size" "$name"',
                "else",
                '  printf "remote-missing\\t%s\\n" "$name"',
                "fi",
            ]
        )

    return "\n".join(lines)


def remote_sizes(host: str, model_dir: str, files: list[dict]) -> dict[str, int]:
    script = remote_status_script(model_dir, files)
    proc = subprocess.run(["ssh", host, "bash", "-s"], input=script, text=True, capture_output=True)
    if proc.returncode != 0:
        die(proc.stderr.strip() or f"could not inspect remote files on {host}")

    sizes: dict[str, int] = {}
    for line in proc.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) == 3 and parts[0] == "remote-size":
            try:
                sizes[parts[2]] = int(parts[1])
            except ValueError:
                pass
    return sizes


def print_plan(host: str, model_dir: str, files: list[dict], sizes: dict[str, int]) -> None:
    print(f"Target: {host}:{model_dir}")
    print()

    for item in files:
        name = item["name"]
        expected = item["expected_size"]
        remote_size = sizes.get(name)
        expected_text = format_size(expected)

        if remote_size is None:
            status = "missing"
        elif expected is not None and remote_size >= expected:
            status = f"exists {format_size(remote_size)}"
        else:
            status = f"partial {format_size(remote_size)}"

        print(f"{status:>18}  expected {expected_text:>10}  {name}")

    print()


def remote_script(model_dir: str, files: list[dict]) -> str:
    lines = [
        "set -euo pipefail",
        f"cd {shlex.quote(model_dir)}",
    ]

    for item in files:
        name = item["name"]
        url = item["url"]
        expected_size = item["expected_size"]
        lines.extend(
            [
                f"name={shlex.quote(name)}",
                f"url={shlex.quote(url)}",
            ]
        )

        if expected_size is None:
            lines.extend(
                [
                    'if [ -s "$name" ]; then',
                    '  printf "exists %s\\n" "$name"',
                    "else",
                    '  printf "downloading %s\\n" "$name"',
                    '  curl -L --fail --continue-at - -o "$name" "$url"',
                    "fi",
                ]
            )
        else:
            lines.extend(
                [
                    f"expected_size={expected_size}",
                    'current_size=0',
                    'if [ -e "$name" ]; then current_size=$(stat -c %s -- "$name"); fi',
                    'if [ "$current_size" -ge "$expected_size" ]; then',
                    '  printf "exists %s\\n" "$name"',
                    "else",
                    '  printf "downloading %s\\n" "$name"',
                    '  curl -L --fail --continue-at - -o "$name" "$url"',
                    "fi",
                ]
            )

    return "\n".join(lines)


def confirm_download() -> bool:
    try:
        answer = input("Download? [y/N] ")
    except EOFError:
        return False
    return answer == "y"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Download configured model files directly on the remote host.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help=f"Download config TOML (default: {DEFAULT_CONFIG})")
    parser.add_argument("--yes", action="store_true", help="Download without prompting")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    files = add_expected_sizes(cfg["files"])
    sizes = remote_sizes(cfg["host"], cfg["dir"], files)
    print_plan(cfg["host"], cfg["dir"], files, sizes)

    if not args.yes and not confirm_download():
        print("Cancelled.")
        return 1

    sys.stdout.flush()
    script = remote_script(cfg["dir"], files)
    proc = subprocess.run(["ssh", cfg["host"], "bash", "-s"], input=script, text=True)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
