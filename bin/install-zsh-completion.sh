#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
COMPLETION_DIR="$ROOT/completions"
COMPLETION_FILE="$COMPLETION_DIR/_llamaup"

mkdir -p "$COMPLETION_DIR"
"$ROOT/llamaup.py" completions zsh > "$COMPLETION_FILE"

printf 'Installed zsh completion: %s\n' "$COMPLETION_FILE"
printf '\nAdd this to your zsh startup if the directory is not already in fpath:\n\n'
# $fpath is intentionally printed literally for the user's shell to expand.
# shellcheck disable=SC2016
printf '  fpath=(%q $fpath)\n' "$COMPLETION_DIR"
printf '  autoload -Uz compinit\n'
printf '  compinit\n'
printf '\nThen restart zsh or run:\n\n'
printf '  exec zsh\n'
