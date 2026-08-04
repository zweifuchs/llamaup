#!/usr/bin/env python3
"""Delete configured model files on the remote host via SSH."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = Path(os.environ.get("LLAMAUP_CONFIG_DIR", ROOT / "config")).expanduser()
DEFAULT_CONFIG = CONFIG_DIR / "delete.toml"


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

    return {"host": host, "dir": model_dir, "files": files}


def remote_script(model_dir: str, files: list[dict], yes: bool) -> str:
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
            ]
        )
        if yes:
            lines.extend(
                [
                    '  rm -- "$name"',
                    '  printf "deleted %s\\n" "$name"',
                ]
            )
        else:
            lines.append('  du -h -- "$name"')
        lines.extend(
            [
                "else",
                '  printf "missing %s\\n" "$name"',
                "fi",
            ]
        )

    return "\n".join(lines)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Delete configured model files on the remote host.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help=f"Delete config TOML (default: {DEFAULT_CONFIG})")
    parser.add_argument("--yes", action="store_true", help="Actually delete files")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    print(f"Target: {cfg['host']}:{cfg['dir']}")
    if not args.yes:
        print("Dry run. Re-run with --yes to delete.")
    print()
    sys.stdout.flush()

    script = remote_script(cfg["dir"], cfg["files"], args.yes)
    proc = subprocess.run(["ssh", cfg["host"], "bash", "-s"], input=script, text=True)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
