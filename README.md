# llamaup

`llamaup` launches a remote
[`llama.cpp`](https://github.com/ggml-org/llama.cpp) server from composable TOML
profiles.

```text
TOML layers -> resolved config -> llama-server command -> SSH/tmux launch
```

It is an opinionated, single-user operations tool published as working
reference software. Version 0.1.0 is a proof-of-work release; configuration and
interfaces may still change.

Python 3.11+ and the standard library are sufficient for the main CLI.

## Requirements

Local machine:

- Python 3.11 or newer
- OpenSSH (`ssh` and `scp`)
- `curl` when using `--wait`
- `rsync` and `ionice` when using the model-copy helper

Remote machine:

- Linux with Bash
- `tmux`
- A built `llama-server`
- SSH access from the local machine
- `curl` for the model-download helper

The local and remote machines may be the same host if SSH is configured
accordingly.

## Install

Clone the repository and put the executable on `PATH`:

```bash
git clone <repository-url>
cd llamaup
ln -s "$PWD/llamaup.py" "$HOME/.local/bin/llamaup"
```

Make sure `$HOME/.local/bin` is in `PATH`. Packaging on PyPI is intentionally
out of scope for this release.

## Configure

Personal configuration is not tracked. Start with the sanitized example:

```bash
cp -a config.example config
```

Then edit at least:

- `config/config.toml`: SSH host, remote application directory, server binary,
  port, and defaults
- `config/profiles/models.toml`: remote model and optional mmproj paths
- `config/aliases.toml`: useful combinations of model, GPU, runtime, and
  sampling profiles
- `config/machine.toml`: optional named GPU targets for `--gpu`

`config/` is ignored by Git so local machine paths and operational queues are
not committed accidentally.

To keep configuration elsewhere, set `LLAMAUP_CONFIG_DIR`:

```bash
export LLAMAUP_CONFIG_DIR="$HOME/.config/llamaup"
cp -a config.example "$LLAMAUP_CONFIG_DIR"
```

The main CLI and all Python helpers in `bin/` honor this variable. Run
`llamaup init` or `llamaup paths` to see the active paths.

## Quick start

After adapting the example configuration:

```bash
llamaup list
llamaup show example --full
llamaup preview example
llamaup go example
llamaup run example --wait
```

Use `preview` before the first launch. It prints the exact command without
contacting the remote host.

## Commands

`llamaup <layers...>` is shorthand for `llamaup run <layers...>`.

| Command | Purpose |
|---|---|
| `list [terms...]` | List and filter aliases and profile fragments |
| `show <layers...>` | Show the resolved configuration |
| `explain <layers...>` | Show resolved values with their sources |
| `compare "<layers...>" ...` | Compare two or more configurations |
| `preview <layers...>` | Print the exact `llama-server` command |
| `go <layers...>` | Interactively inspect and optionally launch |
| `run <layers...>` | Launch remotely, normally in tmux |
| `models` | Compare configured models with remote GGUF files |
| `paths` | Show configuration and runtime paths |
| `completions zsh` | Generate zsh completion source |
| `--version` | Print the installed version |

If no layers are supplied, `[defaults].profile` from `config.toml` is used.

### Common launch options

```text
--dry, --dry-run       print the command without launching
-i, --interactive     inspect before launching
--attach              attach to the remote tmux session
--no-tmux             run in the SSH foreground
--wait                wait for the HTTP endpoint to respond
--session NAME        override the tmux session
--window NAME         override the tmux window
--gpu NAME            apply a target from machine.toml
--model PATH          override the remote model path
--mmproj PATH         override the remote mmproj path
--no-mmproj           disable mmproj
--ctx N               override context size
--kv TYPE             set both KV types; TYPE1,TYPE2 sets them separately
--batch N             override prompt batch size
--ubatch N            override physical micro-batch size
--cache-ram N         override cache RAM in MiB
--fit on|off          override llama.cpp fit mode
--fitt VALUE          override fit thresholds
--port N              override the server port
--param KEY=VALUE     override a supported sampling parameter
--set SECTION.KEY=V   override any configuration value
--jinja               append --jinja
--reasoning MODE      append --reasoning on|off|auto
--flag "..."          append arbitrary llama.cpp arguments
--spec TYPE,COUNT     configure speculative decoding
```

Examples:

```bash
llamaup preview example --ctx 16384 --batch 1024
llamaup show example --section model --section runtime
llamaup explain example --ctx 32768
llamaup compare "example" "example ctx-16k"
llamaup example --model /srv/llama.cpp/models/my-model.gguf
llamaup example --param temp=0.7 --flag "--threads-http 8"
```

CLI overrides are applied after all profiles. `--param` accepts supported
sampling keys; `--set` accepts a general `section.key=value` pair.

## Configuration model

Configuration is loaded in this order:

1. Base values from `config.toml`
2. The default profile when no layer is supplied
3. Recursively expanded aliases
4. Profile fragments, from left to right
5. CLI overrides

Later values win and nested tables are merged. An empty `model.mmproj` disables
the projection file.

Aliases are lists of layers:

```toml
[aliases]
example = [
  "model-example",
  "gpu-single",
  "ctx-8k",
  "kv-q8",
  "no-mmproj",
  "fit-off",
  "sampling-default",
]
```

Profile fragments override only the values they contain:

```toml
[profiles.ctx-16k]
runtime.ctx = 16384

[profiles.sampling-default.sampling]
temp = 0.8
top_p = 0.95
```

Use small reusable fragments for durable settings and CLI flags for one-off
experiments.

## Remote launch behavior

For a normal `run`, `llamaup`:

1. Resolves and validates the local configuration.
2. Uploads generated runner scripts over SSH.
3. Validates the application, server, model, and mmproj paths remotely.
4. Creates the configured tmux session/window if necessary.
5. Stops the process recorded for that target, then starts the new server.
6. Optionally attaches or waits for the HTTP endpoint.

The tmux session itself is not killed. There is currently no separate `stop`
command.

The tool is designed for a trusted, single-user remote account. It writes
target-specific scripts and PID files under remote `/tmp`.

## Local run artifacts

Each real `run` writes private inspection files under
`/tmp/llamaup-$USER/`:

| File | Content |
|---|---|
| `latest.layers` | Selected layers |
| `latest.invocation.sh` | CLI invocation |
| `latest.command.sh` | Resolved server command |
| `latest.resolved.txt` | Resolved configuration |
| `latest.meta` | Hosts, timestamp, session, and window |

`preview` does not write these artifacts.

## Model file helpers

The optional helpers use TOML files in the active configuration directory:

```bash
bin/download-models.py        # inspect, confirm, then download remotely
bin/download-models.py --yes  # download without confirmation

bin/delete-models.py          # dry run: show remote paths and sizes
bin/delete-models.py --yes    # delete the configured basenames

bin/copy-models.py --dry-run
bin/copy-models.py '*.gguf'
bin/copy-models.py -i
```

The example download and deletion queues are empty. File names in the deletion
configuration must be basenames, and deletion remains a dry run unless `--yes`
is supplied.

## Zsh completion

Generate the completion file from the active local configuration:

```bash
bin/install-zsh-completion.sh
fpath=("$PWD/completions" $fpath)
autoload -Uz compinit
compinit
```

Regenerate it after changing aliases or profiles.

## Network safety

The example binds `llama-server` to `0.0.0.0` so a separate control machine can
reach it. This exposes the port on all remote network interfaces. Use it only
on a trusted network or behind an appropriate firewall. Otherwise bind to
`127.0.0.1` and use an SSH tunnel or another authenticated proxy.

`llamaup` does not configure authentication, TLS, or firewall rules.

## Development

Run the dependency-free test suite with:

```bash
python3 -m unittest discover -s tests -v
```

GitHub Actions runs the tests and smoke checks on Python 3.11 and 3.14.

## License

[MIT](LICENSE)
