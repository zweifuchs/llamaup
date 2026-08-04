#!/usr/bin/env python3
"""llamaup — composable TOML profiles for llama.cpp server launches."""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import os
import shlex
import sys
import tomllib
from pathlib import Path, PurePosixPath


APP_NAME = "llamaup"
APP_VERSION = "0.1.0"
SCRIPT_DIR = Path(__file__).resolve().parent
EXAMPLE_CONFIG_DIR = SCRIPT_DIR / "config.example"
CONFIG_DIR = Path(os.environ.get("LLAMAUP_CONFIG_DIR", SCRIPT_DIR / "config")).expanduser()
PROFILES_DIR = CONFIG_DIR / "profiles"
CONFIG_FILE = CONFIG_DIR / "config.toml"
ALIASES_FILE = CONFIG_DIR / "aliases.toml"
MACHINE_FILE = CONFIG_DIR / "machine.toml"


# ── TOML helpers ──────────────────────────────────────────────────────────────


def die(message: str, code: int = 1) -> None:
    """Print an error and exit."""
    print(f"Error: {message}", file=sys.stderr)
    sys.exit(code)


def load_toml(path: Path) -> dict:
    """Read a TOML file and return its dict."""
    try:
        with path.open("rb") as f:
            return tomllib.load(f)
    except tomllib.TOMLDecodeError as exc:
        die(f"invalid TOML in {path}: {exc}")
    except OSError as exc:
        die(f"could not read {path}: {exc}")


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base, returning a new dict."""
    result = copy.deepcopy(base)

    for key, val in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(val, dict):
            result[key] = deep_merge(result[key], val)
        else:
            result[key] = copy.deepcopy(val)

    return result


def record_sources(sources: dict, section: str, values: dict, source_label: str, prefix: str = "") -> None:
    """Record source labels for leaf values in a config section."""
    for key, val in values.items():
        dotted = f"{prefix}.{key}" if prefix else key
        if isinstance(val, dict):
            record_sources(sources, section, val, source_label, dotted)
        else:
            sources[(section, dotted)] = source_label


# ── Value parsing ─────────────────────────────────────────────────────────────


def parse_value(s: str):
    """Parse a string into bool / int / float / None / string."""
    lowered = s.lower()

    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in ("none", "null"):
        return None

    try:
        return int(s)
    except ValueError:
        pass

    try:
        return float(s)
    except ValueError:
        pass

    return s


# ── Config loading ────────────────────────────────────────────────────────────


def load_config() -> dict:
    """Load and return config.toml."""
    if not CONFIG_FILE.exists():
        die(
            f"{CONFIG_FILE} not found. Copy {EXAMPLE_CONFIG_DIR} to "
            f"{CONFIG_DIR} or set LLAMAUP_CONFIG_DIR."
        )
    return load_toml(CONFIG_FILE)


def load_aliases() -> dict:
    """Load and return aliases.toml [aliases]."""
    if not ALIASES_FILE.exists():
        die(f"{ALIASES_FILE} not found.")

    data = load_toml(ALIASES_FILE)
    aliases = data.get("aliases", {})

    if not isinstance(aliases, dict):
        die(f"{ALIASES_FILE}: [aliases] must be a table")

    for name, value in aliases.items():
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            die(f"{ALIASES_FILE}: alias '{name}' must be a list of strings")

    return aliases


def load_profiles() -> dict:
    """Load all profile fragments from profiles/*.toml."""
    profiles: dict = {}

    if not PROFILES_DIR.is_dir():
        die(f"{PROFILES_DIR} not found.")

    for toml_file in sorted(PROFILES_DIR.glob("*.toml")):
        data = load_toml(toml_file)
        profiles_section = data.get("profiles", {})

        if not isinstance(profiles_section, dict):
            die(f"{toml_file}: [profiles] must be a table")

        for profile_name, profile_data in profiles_section.items():
            if profile_name in profiles:
                die(f"duplicate profile '{profile_name}' in {toml_file}")

            if not isinstance(profile_data, dict):
                die(f"{toml_file}: profile '{profile_name}' must be a table")

            profiles[profile_name] = profile_data

    return profiles


def load_machine(required: bool = False) -> dict:
    """Load machine-local GPU target config from machine.toml."""
    if not MACHINE_FILE.exists():
        if required:
            die(f"{MACHINE_FILE} not found.")
        return {}

    data = load_toml(MACHINE_FILE)
    gpus = data.get("gpus", {})
    if not isinstance(gpus, dict):
        die(f"{MACHINE_FILE}: [gpus] must be a table")

    for name, cfg in gpus.items():
        if not isinstance(cfg, dict):
            die(f"{MACHINE_FILE}: GPU target '{name}' must be a table")

    return data


# ── Profile resolution ───────────────────────────────────────────────────────


def resolve_aliases(names: list[str], aliases: dict) -> list[str]:
    """Resolve layer names through aliases, detecting cycles.

    No deduplication: layers and aliases expand exactly where they appear,
    so later fragments can override earlier fragments.
    """
    resolved: list[str] = []
    stack: list[str] = []

    def walk(name: str) -> None:
        if name in stack:
            start = stack.index(name)
            cycle = " -> ".join(stack[start:] + [name])
            die(f"alias cycle detected: {cycle}")

        if name in aliases:
            stack.append(name)
            for sub in aliases[name]:
                walk(sub)
            stack.pop()
        else:
            resolved.append(name)

    for name in names:
        walk(name)

    return resolved


def resolve_with_sources(layers_str: str | None = None, include_base: bool = True) -> tuple[dict, dict, list[str]]:
    """Resolve selected layers and track the source of each final value.

    Returns:
        resolved: The final merged config dict.
        sources: A map of (section, key) -> source_string.
        expanded: The list of expanded profile names.
    """
    config = load_config()
    aliases = load_aliases()
    profiles = load_profiles()

    resolved: dict = {}
    sources: dict[tuple[str, str], str] = {}

    # 1. Base defaults
    if include_base:
        for section in ("local", "remote", "server", "gpu", "runtime", "model", "kv", "sampling", "raw", "diagnostics", "spec"):
            if section in config:
                sec_data = config[section]
                resolved[section] = copy.deepcopy(sec_data)
                for k, v in sec_data.items():
                    sources[(section, k)] = "config.toml"

    # 2. Default profile
    if layers_str is None or layers_str.strip() == "":
        default_profile = config.get("defaults", {}).get("profile")
        layers_str = default_profile or ""

    layer_names = layers_str.split() if layers_str.strip() else []
    expanded = resolve_aliases(layer_names, aliases)

    for name in expanded:
        if name not in profiles:
            die(f"unknown profile '{name}'")
        
        profile_data = profiles[name]
        source_label = f"profile: {name}"
        
        for section, values in profile_data.items():
            if not isinstance(values, dict):
                continue

            resolved[section] = deep_merge(resolved.get(section, {}), values)
            record_sources(sources, section, values, source_label)

    return resolved, sources, expanded


def resolve(layers_str: str | None = None, include_base: bool = True) -> dict:
    """Resolve selected layers into one final config dict."""
    resolved, _, _ = resolve_with_sources(layers_str, include_base)
    return resolved


# ── Validation ────────────────────────────────────────────────────────────────


REQUIRED_VALUES = [
    ("remote", "app_dir"),
    ("remote", "server"),
    ("server", "host"),
    ("server", "port"),
    ("gpu", "ngl"),
    ("gpu", "split_mode"),
    ("gpu", "flash_attention"),
    ("runtime", "parallel_slots"),
    ("runtime", "batch"),
    ("runtime", "ubatch"),
    ("runtime", "ctx"),
    ("kv", "ctk"),
    ("kv", "ctv"),
    ("model", "path"),
]


def validate(resolved: dict, die_on_error: bool = True) -> list[str]:
    """Check that all required config values are present."""
    errors = []
    for section, key in REQUIRED_VALUES:
        val = resolved.get(section, {}).get(key)
        if val is None or val == "":
            errors.append(f"missing required config value: {section}.{key}")

    if errors and die_on_error:
        die("\n".join(errors))

    return errors


# ── Command generation ────────────────────────────────────────────────────────


SAMPLING_FLAGS = {
    "temp": "--temp",
    "top_p": "--top-p",
    "top_k": "--top-k",
    "min_p": "--min-p",
    "repeat_last_n": "--repeat-last-n",
    "repeat_penalty": "--repeat-penalty",
    "presence_penalty": "--presence-penalty",
    "frequency_penalty": "--frequency-penalty",
    "dry_multiplier": "--dry-multiplier",
    "dry_base": "--dry-base",
    "dry_allowed_length": "--dry-allowed-length",
    "dry_penalty_last_n": "--dry-penalty-last-n",
}

SAMPLING_KEY_MAP = {}
for key in SAMPLING_FLAGS:
    SAMPLING_KEY_MAP[key] = key
    SAMPLING_KEY_MAP[key.replace("_", "-")] = key

DEFAULT_VISION_PROFILE = "mmproj-qwen27"

# Speculative decoding flags
SPEC_FLAGS = {
    "type": "--spec-type",
    "draft_n_max": "--spec-draft-n-max",
}

# Diagnostics: boolean keys that become bare llama-server flags
DIAGNOSTIC_FLAGS = {
    "metrics": "--metrics",
    "slots": "--slots",
    "log_timestamps": "--log-timestamps",
    "log_prefix": "--log-prefix",
    "verbose": "--verbose",
    "perf": "--perf",
}

# Diagnostics: numeric keys that become --flag value
DIAGNOSTIC_NUM_FLAGS = {
    "log_verbosity": "--log-verbosity",
}


def build_command(resolved: dict) -> str:
    """Build a llama-server command line from a resolved config dict."""
    validate(resolved)

    remote = resolved.get("remote", {})
    server_cfg = resolved.get("server", {})
    gpu = resolved.get("gpu", {})
    runtime = resolved.get("runtime", {})
    model = resolved.get("model", {})
    kv = resolved.get("kv", {})
    sampling = resolved.get("sampling", {})
    raw = resolved.get("raw", {})

    binary = remote.get("server", "llama-server")
    parts = [binary]

    parts.extend(["--host", str(server_cfg.get("host", "0.0.0.0"))])
    parts.extend(["--port", str(server_cfg.get("port", 8082))])

    parts.extend(["-ngl", str(gpu.get("ngl", "all"))])
    parts.extend(["-sm", str(gpu.get("split_mode", "layer"))])
    tensor_split = gpu.get("tensor_split")
    if tensor_split:
        parts.extend(["-ts", str(tensor_split)])
    parts.extend(["-fa", str(gpu.get("flash_attention", "on"))])

    parts.extend(["-np", str(runtime.get("parallel_slots", 1))])
    parts.extend(["-b", str(runtime.get("batch", 2048))])
    parts.extend(["-ub", str(runtime.get("ubatch", 512))])
    parts.extend(["-c", str(runtime.get("ctx", 4096))])

    parts.extend(["-ctk", str(kv.get("ctk", "f16"))])
    parts.extend(["-ctv", str(kv.get("ctv", "f16"))])

    fit = runtime.get("fit", "off")
    parts.extend(["-fit", str(fit)])
    if fit == "on" and runtime.get("fitt"):
        parts.extend(["-fitt", str(runtime["fitt"])])

    if runtime.get("cont_batching"):
        parts.append("-cb")
    cache_ram = runtime.get("cache_ram")
    if cache_ram is not None:
        parts.extend(["--cache-ram", str(cache_ram)])
    if runtime.get("mlock"):
        parts.append("--mlock")

    for key, flag in SAMPLING_FLAGS.items():
        val = sampling.get(key)
        if val is not None:
            parts.extend([flag, str(val)])

    model_path = model.get("path")
    if model_path:
        parts.extend(["-m", model_path])

    mmproj = model.get("mmproj")
    if mmproj:
        parts.extend(["--mmproj", mmproj])

    chat_template_kwargs = model.get("chat_template_kwargs")
    if chat_template_kwargs:
        parts.extend(["--chat-template-kwargs", str(chat_template_kwargs)])

    raw_flags = raw.get("flags", [])
    if isinstance(raw_flags, list):
        parts.extend(str(flag) for flag in raw_flags)
    elif isinstance(raw_flags, str):
        parts.append(raw_flags)
    elif raw_flags:
        die("raw.flags must be a string or a list")

    # Speculative decoding
    spec = resolved.get("spec", {})
    for key, flag in SPEC_FLAGS.items():
        val = spec.get(key)
        if val is not None:
            parts.extend([flag, str(val)])

    # Diagnostics: boolean toggles that become bare flags
    diagnostics = resolved.get("diagnostics", {})
    for key, flag in DIAGNOSTIC_FLAGS.items():
        if diagnostics.get(key):
            parts.append(flag)

    # Diagnostics: numeric keys that become --flag value
    for key, flag in DIAGNOSTIC_NUM_FLAGS.items():
        val = diagnostics.get(key)
        if val is not None and val != 0:
            parts.extend([flag, str(val)])

    return " ".join(shlex.quote(str(p)) for p in parts)


# ── CLI overrides ─────────────────────────────────────────────────────────────


def apply_cli_overrides_with_sources(resolved: dict, sources: dict, args: argparse.Namespace) -> None:
    """Apply CLI flags as overrides on top of the resolved config, tracking sources.
    
    Modifies resolved and sources in place.
    """
    if getattr(args, "gpu_target", None) is not None:
        apply_gpu_target(resolved, sources, args.gpu_target)

    if getattr(args, "session", None):
        resolved.setdefault("remote", {})["tmux_session"] = args.session
        sources[("remote", "tmux_session")] = "cli: --session"

    if getattr(args, "window", None):
        resolved.setdefault("remote", {})["tmux_window"] = args.window
        sources[("remote", "tmux_window")] = "cli: --window"

    if getattr(args, "ctx", None) is not None:
        resolved.setdefault("runtime", {})["ctx"] = args.ctx
        sources[("runtime", "ctx")] = "cli: --ctx"

    if getattr(args, "kv", None) is not None:
        kv_value = args.kv
        if "," in kv_value:
            ctk, ctv = kv_value.split(",", 1)
            resolved.setdefault("kv", {})["ctk"] = ctk.strip()
            resolved.setdefault("kv", {})["ctv"] = ctv.strip()
            sources[("kv", "ctk")] = "cli: --kv"
            sources[("kv", "ctv")] = "cli: --kv"
        else:
            resolved.setdefault("kv", {})["ctk"] = kv_value
            resolved.setdefault("kv", {})["ctv"] = kv_value
            sources[("kv", "ctk")] = "cli: --kv"
            sources[("kv", "ctv")] = "cli: --kv"

    vision = getattr(args, "vision", None)
    if vision is True:
        apply_vision_default(resolved, sources)
    elif vision:
        resolved.setdefault("model", {})["mmproj"] = vision
        sources[("model", "mmproj")] = "cli: --vision"

    if getattr(args, "no_mmproj", False):
        resolved.setdefault("model", {})["mmproj"] = ""
        sources[("model", "mmproj")] = "cli: --no-mmproj"

    if getattr(args, "mmproj", None) is not None:
        resolved.setdefault("model", {})["mmproj"] = args.mmproj
        sources[("model", "mmproj")] = "cli: --mmproj"

    if getattr(args, "model", None) is not None:
        resolved.setdefault("model", {})["path"] = args.model
        sources[("model", "path")] = "cli: --model"

    if getattr(args, "batch", None) is not None:
        resolved.setdefault("runtime", {})["batch"] = args.batch
        sources[("runtime", "batch")] = "cli: --batch"

    if getattr(args, "ubatch", None) is not None:
        resolved.setdefault("runtime", {})["ubatch"] = args.ubatch
        sources[("runtime", "ubatch")] = "cli: --ubatch"

    if getattr(args, "cache_ram", None) is not None:
        resolved.setdefault("runtime", {})["cache_ram"] = args.cache_ram
        sources[("runtime", "cache_ram")] = "cli: --cache-ram"

    if getattr(args, "fit", None) is not None:
        resolved.setdefault("runtime", {})["fit"] = args.fit
        sources[("runtime", "fit")] = "cli: --fit"

    if getattr(args, "fitt", None) is not None:
        resolved.setdefault("runtime", {})["fitt"] = args.fitt
        sources[("runtime", "fitt")] = "cli: --fitt"

    if getattr(args, "port", None) is not None:
        resolved.setdefault("server", {})["port"] = args.port
        sources[("server", "port")] = "cli: --port"

    for key in SAMPLING_FLAGS:
        val = getattr(args, key, None)
        if val is not None:
            resolved.setdefault("sampling", {})[key] = parse_value(val)
            sources[("sampling", key)] = f"cli: --{key.replace('_', '-')}"

    if getattr(args, "param", None):
        for param in args.param:
            if "=" not in param:
                die("--param requires key=value format")

            key, value = param.split("=", 1)
            normalized = key.replace("-", "_")
            canonical = SAMPLING_KEY_MAP.get(normalized)

            if canonical is None:
                die(f"unknown sampling parameter '{key}'")

            resolved.setdefault("sampling", {})[canonical] = parse_value(value)
            sources[("sampling", canonical)] = f"cli: --param {key}"

    if getattr(args, "set", None):
        for setting in args.set:
            if "=" not in setting:
                die("--set requires section.key=value format")

            section_key, value = setting.split("=", 1)
            if "." not in section_key:
                die("--set requires section.key=value format")

            section, key = section_key.split(".", 1)
            resolved.setdefault(section, {})[key] = parse_value(value)
            sources[(section, key)] = f"cli: --set {section_key}"

    if getattr(args, "jinja", False):
        append_raw_flags(resolved, ["--jinja"], "--jinja")
        sources[("raw", "flags")] = "cli: --jinja"

    if getattr(args, "reasoning", None) is not None:
        append_raw_flags(resolved, ["--reasoning", args.reasoning], "--reasoning")
        sources[("raw", "flags")] = "cli: --reasoning"

    if getattr(args, "raw", None):
        for raw_str in args.raw:
            append_raw_flags(resolved, shlex.split(raw_str), "--raw")
            sources[("raw", "flags")] = "cli: --raw"

    if getattr(args, "flag", None):
        for raw_str in args.flag:
            append_raw_flags(resolved, shlex.split(raw_str), "--flag")
            sources[("raw", "flags")] = "cli: --flag"

    if getattr(args, "spec", None) is not None:
        spec_value = args.spec
        if "," in spec_value:
            parts = spec_value.split(",", 1)
            resolved.setdefault("spec", {})["type"] = parts[0].strip()
            resolved.setdefault("spec", {})["draft_n_max"] = int(parts[1].strip())
            sources[("spec", "type")] = "cli: --spec"
            sources[("spec", "draft_n_max")] = "cli: --spec"
        else:
            die("--spec requires type,count format (e.g. draft-mtp,2)")


def apply_vision_default(resolved: dict, sources: dict) -> None:
    """Enable the default Qwen mmproj as a vision add-on."""
    profiles = load_profiles()
    profile = profiles.get(DEFAULT_VISION_PROFILE, {})
    model = profile.get("model", {}) if isinstance(profile, dict) else {}
    mmproj = model.get("mmproj") if isinstance(model, dict) else None
    if not mmproj:
        die(f"default vision profile '{DEFAULT_VISION_PROFILE}' does not define model.mmproj")

    resolved.setdefault("model", {})["mmproj"] = mmproj
    sources[("model", "mmproj")] = "cli: --vision"


def append_raw_flags(resolved: dict, flags: list[str], source: str) -> None:
    """Append raw llama.cpp flags to the resolved config."""
    resolved.setdefault("raw", {})
    resolved["raw"].setdefault("flags", [])

    if not isinstance(resolved["raw"]["flags"], list):
        die(f"raw.flags must be a list when using {source}")

    resolved["raw"]["flags"].extend(flags)


def apply_gpu_target(resolved: dict, sources: dict, target_name: str) -> None:
    """Apply a named GPU target from config/machine.toml."""
    machine = load_machine(required=True)
    gpus = machine.get("gpus", {})
    target = gpus.get(target_name)
    if target is None:
        known = ", ".join(sorted(gpus.keys())) or "(none)"
        die(f"unknown GPU target '{target_name}' in {MACHINE_FILE}; known targets: {known}")

    if "cuda_visible_devices" in target:
        cuda_visible_devices = target.get("cuda_visible_devices")
        if cuda_visible_devices in ("", None):
            resolved.setdefault("local", {}).pop("cuda_visible_devices", None)
        else:
            resolved.setdefault("local", {})["cuda_visible_devices"] = str(cuda_visible_devices)
            sources[("local", "cuda_visible_devices")] = f"machine: {target_name}"

    gpu_map = {
        "ngl": "ngl",
        "split_mode": "split_mode",
        "tensor_split": "tensor_split",
        "flash_attention": "flash_attention",
    }
    for machine_key, config_key in gpu_map.items():
        if machine_key in target:
            resolved.setdefault("gpu", {})[config_key] = target[machine_key]
            sources[("gpu", config_key)] = f"machine: {target_name}"

    if "port" in target:
        resolved.setdefault("server", {})["port"] = target["port"]
        sources[("server", "port")] = f"machine: {target_name}"

    if "session" in target:
        resolved.setdefault("remote", {})["tmux_window"] = str(target["session"])
        sources[("remote", "tmux_window")] = f"machine: {target_name}"

    if "tmux_session" in target:
        resolved.setdefault("remote", {})["tmux_session"] = str(target["tmux_session"])
        sources[("remote", "tmux_session")] = f"machine: {target_name}"

    if "tmux_window" in target:
        resolved.setdefault("remote", {})["tmux_window"] = str(target["tmux_window"])
        sources[("remote", "tmux_window")] = f"machine: {target_name}"


def apply_cli_overrides(resolved: dict, args: argparse.Namespace) -> dict:
    """Apply CLI flags as overrides on top of the resolved config."""
    resolved = copy.deepcopy(resolved)
    apply_cli_overrides_with_sources(resolved, {}, args)
    return resolved


# ── Local runtime artifacts ─────────────────────────────────────────────────────

RUNTIME_DIR = Path(f"/tmp/{APP_NAME}-{os.environ.get('USER', 'user')}")


def runtime_state_dir() -> Path:
    """Return the local runtime artifacts directory."""
    return RUNTIME_DIR


def format_resolved(resolved: dict) -> str:
    """Format resolved config sections for human readability."""
    sections = ("local", "remote", "server", "gpu", "runtime", "model", "kv", "sampling", "raw", "diagnostics", "spec")
    lines = []

    for section in sections:
        data = resolved.get(section)
        if data:
            lines.append(f"[{section}]")
            for k, v in sorted(data.items()):
                lines.append(f"  {k} = {v!r}")
            lines.append("")

    return "\n".join(lines)


def format_explained(resolved: dict, sources: dict, layers: str, expanded: list[str], include_base: bool) -> str:
    """Format resolved config with source annotations."""
    sections = ("local", "remote", "server", "gpu", "runtime", "model", "kv", "sampling", "raw", "diagnostics", "spec")
    lines = []

    lines.append(f"Layers: {layers or '(default)'}")
    lines.append(f"Expanded: {' '.join(expanded)}")
    lines.append(f"Defaults: {'included' if include_base else 'excluded'}")
    lines.append("")

    for section in sections:
        data = resolved.get(section)
        if data:
            lines.append(f"[{section}]")
            for k, v in sorted(data.items()):
                src = sources.get((section, k), "unknown")
                lines.append(f"  {k} = {v!r}        # {src}")
            lines.append("")

    return "\n".join(lines)


def write_text_private(path: Path, content: str, mode: int = 0o600) -> None:
    """Write content to a file with restricted permissions."""
    path.write_text(content)
    path.chmod(mode)


def write_local_run_artifacts(layers_display: str, resolved: dict, command: str, invocation: str) -> None:
    """Write local inspection artifacts for the current run.

    Creates files in /tmp/llamaup-$USER/ with the latest resolved run info.
    """
    try:
        state_dir = runtime_state_dir()
        state_dir.mkdir(parents=True, exist_ok=True)
        state_dir.chmod(0o700)

        # latest.layers
        write_text_private(state_dir / "latest.layers", layers_display + "\n")

        # latest.invocation.sh
        write_text_private(
            state_dir / "latest.invocation.sh",
            "#!/usr/bin/env bash\n" + invocation + "\n",
            mode=0o700,
        )

        # latest.command.sh
        write_text_private(
            state_dir / "latest.command.sh",
            "#!/usr/bin/env bash\n" + command + "\n",
            mode=0o700,
        )

        # latest.resolved.txt
        write_text_private(state_dir / "latest.resolved.txt", format_resolved(resolved) + "\n")

        # latest.meta
        remote = resolved.get("remote", {})
        local_cfg = resolved.get("local", {})
        meta_lines = [
            f"created_at = '{datetime.datetime.now().astimezone().isoformat(timespec='seconds')}'",
            f"local_host = '{os.uname().nodename}'",
            f"local_user = '{os.environ.get('USER', 'user')}'",
            f"remote_host = '{local_cfg.get('host_alias', 'llama-host')}'",
            f"tmux_session = '{tmux_session_name(resolved)}'",
            f"tmux_window = '{tmux_window_name(resolved)}'",
        ]
        write_text_private(state_dir / "latest.meta", "\n".join(meta_lines) + "\n")

        print(f"Local run artifacts: {state_dir}", file=sys.stderr)
    except OSError as exc:
        print(f"Warning: failed to write local run artifacts: {exc}", file=sys.stderr)


# ── Commands ──────────────────────────────────────────────────────────────────


def cmd_init(args: argparse.Namespace) -> None:
    """Show the active config directory and example setup command."""
    print(f"CONFIG_DIR={CONFIG_DIR}")
    if CONFIG_FILE.exists():
        print("Config is ready.")
    else:
        print(f"Example config: {EXAMPLE_CONFIG_DIR}")
        print(f"Copy it with: cp -a {EXAMPLE_CONFIG_DIR} {CONFIG_DIR}")


def cmd_list(args: argparse.Namespace) -> None:
    """List aliases and profile fragments, optionally filtered by search terms."""
    aliases = load_aliases()
    profiles = load_profiles()
    terms = [term.lower() for term in getattr(args, "terms", [])]

    def matches(haystack: str) -> bool:
        text = haystack.lower()
        return all(term in text for term in terms)

    alias_rows = []
    for name in sorted(aliases.keys()):
        expanded = " ".join(aliases[name])
        resolved = " ".join(resolve_aliases([name], aliases))
        if not terms or matches(f"{name} {expanded} {resolved}"):
            alias_rows.append((name, expanded))

    profile_rows = []
    for name in sorted(profiles.keys()):
        fragment = profiles[name]
        sections = ", ".join(fragment.keys())
        fragment_text = json.dumps(fragment, sort_keys=True)
        if not terms or matches(f"{name} {sections} {fragment_text}"):
            profile_rows.append((name, sections))

    print("Aliases:")
    if alias_rows:
        for name, expanded in alias_rows:
            print(f"  {name:30s} -> {expanded}")
    else:
        print("  none")

    if terms and profile_rows:
        print()
        print("Matching profile fragments:")
    elif not terms:
        print()
        print("Profile fragments:")

    for name, sections in profile_rows:
        print(f"  {name:30s} [{sections}]")


def cmd_compare(args: argparse.Namespace) -> None:
    """Compare multiple layer configurations."""
    configs = []
    for layers_str in args.configs:
        resolved = resolve(layers_str)
        configs.append((layers_str, resolved))

    compare_sections = ["server", "gpu", "runtime", "model", "kv", "sampling", "raw", "diagnostics", "spec"]

    all_keys: dict[str, set] = {}
    for _, resolved in configs:
        for section in compare_sections:
            data = resolved.get(section, {})
            if data:
                all_keys.setdefault(section, set()).update(data.keys())

    label_width = max(len(label) for label, _ in configs)

    for section in compare_sections:
        keys = sorted(all_keys.get(section, []))
        if not keys:
            continue

        for key in keys:
            print(f"[{section}.{key}]")
            for label, resolved in configs:
                val = resolved.get(section, {}).get(key)
                val_str = "—" if val is None else repr(val)
                print(f"  {label:<{label_width}}  {val_str}")
            print()


def cmd_show(args: argparse.Namespace) -> None:
    """Resolve layers and print the resulting config sections."""
    layers = " ".join(args.layers) if args.layers else None
    include_base = getattr(args, "full", False)

    resolved = resolve(layers, include_base=include_base)
    resolved = apply_cli_overrides(resolved, args)

    layers_display = layers or ("(default)" if include_base else "(none)")
    print(f"Layers: {layers_display}")
    print()

    sections = ("local", "remote", "server", "gpu", "runtime", "model", "kv", "sampling", "spec")
    filter_sections = getattr(args, "section", None)

    for section in sections:
        if filter_sections and section not in filter_sections:
            continue

        data = resolved.get(section)
        if data:
            print(f"[{section}]")
            for k, v in sorted(data.items()):
                print(f"  {k} = {v!r}")
            print()

    raw = resolved.get("raw")
    if raw and (not filter_sections or "raw" in filter_sections):
        print("[raw]")
        for k, v in sorted(raw.items()):
            print(f"  {k} = {v!r}")
        print()

    diag = resolved.get("diagnostics")
    if diag and (not filter_sections or "diagnostics" in filter_sections):
        print("[diagnostics]")
        for k, v in sorted(diag.items()):
            print(f"  {k} = {v!r}")
        print()


def cmd_explain(args: argparse.Namespace) -> None:
    """Resolve layers and print the resulting config with source annotations."""
    layers = " ".join(args.layers) if args.layers else None
    include_base = True

    resolved, sources, expanded = resolve_with_sources(layers, include_base=include_base)
    apply_cli_overrides_with_sources(resolved, sources, args)

    filter_sections = getattr(args, "section", None)
    
    if filter_sections:
        filtered_resolved = {s: resolved[s] for s in filter_sections if s in resolved}
        output = format_explained(filtered_resolved, sources, layers, expanded, include_base)
    else:
        output = format_explained(resolved, sources, layers, expanded, include_base)

    print(output)


def cmd_preview(args: argparse.Namespace) -> None:
    """Resolve layers and print the exact llama-server command line."""
    layers = " ".join(args.layers) if args.layers else None

    resolved = resolve(layers)
    resolved = apply_cli_overrides(resolved, args)

    errors = validate(resolved, die_on_error=False)
    if errors:
        print(f"Error: incomplete config ({len(errors)} missing values)", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        sys.exit(1)

    cmd = build_command(resolved)
    print(cmd)


def format_launch_summary(layers_display: str, resolved: dict, command: str) -> str:
    """Return a compact launch summary for interactive mode."""
    local_cfg = resolved.get("local", {})
    remote = resolved.get("remote", {})
    server = resolved.get("server", {})
    gpu = resolved.get("gpu", {})
    runtime = resolved.get("runtime", {})
    model = resolved.get("model", {})
    kv = resolved.get("kv", {})
    sampling = resolved.get("sampling", {})
    raw = resolved.get("raw", {})

    mmproj = model.get("mmproj") or "off"
    raw_flags = raw.get("flags")
    if isinstance(raw_flags, list):
        raw_display = " ".join(str(flag) for flag in raw_flags) or "off"
    elif raw_flags:
        raw_display = str(raw_flags)
    else:
        raw_display = "off"

    lines = [
        f"layers  {layers_display}",
        f"target  {local_cfg.get('host_alias', 'llama-host')} / session {tmux_session_name(resolved)} / window {tmux_window_name(resolved)} / port {server.get('port')}",
        f"cuda    {local_cfg.get('cuda_visible_devices', 'default')}",
        f"gpu     -sm {gpu.get('split_mode')} / -ts {gpu.get('tensor_split') or 'off'}",
        f"model   {PurePosixPath(str(model.get('path', ''))).name}",
        f"ctx     {runtime.get('ctx')}",
        f"batch   {runtime.get('batch')} / ubatch {runtime.get('ubatch')}",
        f"kv      {kv.get('ctk')} / {kv.get('ctv')}",
        f"fit     {runtime.get('fit', 'off')}" + (f" / {runtime.get('fitt')}" if runtime.get("fit") == "on" and runtime.get("fitt") else ""),
        f"sample  temp {sampling.get('temp', '-')} / top-p {sampling.get('top_p', '-')} / min-p {sampling.get('min_p', '-')}",
        f"mmproj  {PurePosixPath(str(mmproj)).name if mmproj != 'off' else 'off'}",
        f"raw     {raw_display}",
        "",
        f"command {command}",
    ]
    return "\n".join(lines)


def interactive_launch_prompt(layers_display: str, resolved: dict, sources: dict, expanded: list[str], command: str) -> bool:
    """Return True when the user chooses to run."""
    print(format_launch_summary(layers_display, resolved, command))
    print()

    while True:
        try:
            choice = input("[enter/r]un  [p]review  [s]how  [e]xplain  [q]uit > ").strip().lower()
        except EOFError:
            print()
            return False

        if choice in ("", "r", "run"):
            return True
        if choice in ("q", "quit", "exit"):
            return False
        if choice in ("p", "preview"):
            print(command)
            continue
        if choice in ("s", "show"):
            print(format_resolved(resolved))
            continue
        if choice in ("e", "explain"):
            print(format_explained(resolved, sources, layers_display, expanded, include_base=True))
            continue

        print("Choose Enter/r, p, s, e, or q.")


def safe_runtime_name(name: str) -> str:
    """Return a filesystem-safe name for /tmp runtime files."""
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in name)


def tmux_session_name(resolved: dict) -> str:
    """Return the tmux session for a resolved launch."""
    return str(resolved.get("remote", {}).get("tmux_session", "llama"))


def tmux_window_name(resolved: dict) -> str:
    """Return the tmux window for a resolved launch."""
    remote = resolved.get("remote", {})
    return str(remote.get("tmux_window") or remote.get("tmux_session") or "llama")


def runtime_identity(session: str, window: str) -> str:
    """Return a filesystem-safe identity for per-window remote artifacts."""
    return f"{safe_runtime_name(session)}-{safe_runtime_name(window)}"


def human_size(num_bytes: int) -> str:
    """Format a byte count for compact terminal output."""
    units = ("B", "K", "M", "G", "T")
    size = float(num_bytes)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            if unit == "B":
                return f"{int(size)}B"
            if size >= 10:
                return f"{size:.0f}{unit}"
            return f"{size:.1f}{unit}"
        size /= 1024
    return f"{num_bytes}B"


def configured_model_profiles() -> dict[str, dict]:
    """Return profiles that define model paths or mmproj paths."""
    profiles = load_profiles()
    configured = {}

    for name, data in profiles.items():
        model = data.get("model")
        if not isinstance(model, dict):
            continue

        path = model.get("path")
        mmproj = model.get("mmproj")
        if path or mmproj:
            configured[name] = {"path": path, "mmproj": mmproj}

    return configured


def default_remote_models_dir(config: dict, configured: dict[str, dict]) -> str:
    """Pick the remote models directory from config or known model profile paths."""
    remote = config.get("remote", {})
    if remote.get("models_dir"):
        return str(remote["models_dir"])

    for item in configured.values():
        path = item.get("path") or item.get("mmproj")
        if path:
            return str(PurePosixPath(path).parent)

    return str(PurePosixPath(str(remote.get("app_dir", "/srv/llama.cpp"))) / "models")


def remote_model_inventory(host: str, models_dir: str) -> list[dict]:
    """Ask the remote machine for GGUF files in its model directory."""
    import subprocess

    remote_script = r"""
import glob
import json
import os
import sys

models_dir = sys.argv[1]
items = []
for path in sorted(glob.glob(os.path.join(models_dir, "*.gguf"))):
    try:
        st = os.stat(path)
    except OSError as exc:
        items.append({"path": path, "name": os.path.basename(path), "error": str(exc)})
        continue
    items.append({
        "path": path,
        "name": os.path.basename(path),
        "size": st.st_size,
        "mtime": int(st.st_mtime),
    })

print(json.dumps(items))
"""

    result = subprocess.run(
        ["ssh", host, "python3", "-", models_dir],
        input=remote_script,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        message = result.stderr.strip() or result.stdout.strip() or f"ssh exited with {result.returncode}"
        die(f"could not list remote models on {host}: {message}")

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        die(f"could not parse remote model inventory from {host}: {exc}")

    if not isinstance(data, list):
        die(f"remote model inventory from {host} had unexpected shape")

    return data


def cmd_models(args: argparse.Namespace) -> None:
    """List configured model profiles and GGUF files present on the remote host."""
    config = load_config()
    host = config.get("local", {}).get("host_alias", "llama-host")
    configured = configured_model_profiles()
    models_dir = args.dir or default_remote_models_dir(config, configured)

    inventory = [] if args.configured_only else remote_model_inventory(host, models_dir)
    by_path = {item.get("path"): item for item in inventory}
    configured_paths = {item.get("path") for item in configured.values() if item.get("path")}
    configured_mmprojs = {item.get("mmproj") for item in configured.values() if item.get("mmproj")}

    print("Configured model profiles:")
    for name in sorted(configured):
        item = configured[name]
        path = item.get("path")
        mmproj = item.get("mmproj")
        display_path = path or mmproj
        remote_item = by_path.get(display_path)
        size = human_size(remote_item["size"]) if remote_item and "size" in remote_item else "?"
        marker = ""
        if display_path and remote_item is None and inventory:
            marker = " missing"
        elif remote_item and remote_item.get("size") == 0:
            marker = " zero-byte"
        basename = PurePosixPath(display_path).name if display_path else "(no path)"
        if not path and mmproj:
            basename = f"mmproj: {basename}"
        print(f"  {name:24s} {size:>6s}  {basename}{marker}")
        if path and mmproj:
            mmproj_item = by_path.get(mmproj)
            mmproj_marker = "" if mmproj_item or not inventory else " missing"
            print(f"  {'':24s} {'':>6s}  mmproj: {PurePosixPath(mmproj).name}{mmproj_marker}")

    if args.configured_only:
        return

    print()
    print(f"Remote GGUF files on {host}:{models_dir}:")
    for item in inventory:
        path = item.get("path")
        name = item.get("name", PurePosixPath(str(path)).name)
        size = item.get("size")
        size_str = human_size(size) if isinstance(size, int) else "?"
        labels = []
        if path in configured_paths:
            labels.append("model")
        if path in configured_mmprojs:
            labels.append("mmproj")
        if size == 0:
            labels.append("zero-byte")
        suffix = f"  [{', '.join(labels)}]" if labels else ""
        print(f"  {size_str:>6s}  {name}{suffix}")

    unconfigured = [
        item for item in inventory
        if item.get("path") not in configured_paths and item.get("path") not in configured_mmprojs
    ]
    if unconfigured:
        print()
        print("Unconfigured GGUF files:")
        for item in unconfigured:
            size = item.get("size")
            size_str = human_size(size) if isinstance(size, int) else "?"
            labels = " zero-byte" if size == 0 else ""
            print(f"  {size_str:>6s}  {item.get('name')}{labels}")


def make_runner_script(resolved: dict, layers_display: str, command: str, session: str = "llama", window: str = "llama") -> str:
    remote = resolved["remote"]
    model = resolved["model"]
    local_cfg = resolved.get("local", {})

    server_path = remote["server"]
    app_dir = remote["app_dir"]
    model_path = model["path"]
    mmproj = model.get("mmproj") or ""
    cuda_visible_devices = local_cfg.get("cuda_visible_devices")

    user = os.environ.get("USER", "user")
    identity = runtime_identity(session, window)
    pidfile = f"/tmp/llamaup-{user}-{identity}.pid"

    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        f"APP_DIR={shlex.quote(app_dir)}",
        f"SERVER={shlex.quote(server_path)}",
        f"MODEL={shlex.quote(model_path)}",
        f"MMPROJ={shlex.quote(mmproj)}",
        f"LAYERS={shlex.quote(layers_display)}",
        f"COMMAND={shlex.quote(command)}",
        f"PIDFILE={shlex.quote(pidfile)}",
        "",
    ]

    if cuda_visible_devices is not None:
        lines.append(f'export CUDA_VISIBLE_DEVICES={shlex.quote(str(cuda_visible_devices))}')
        lines.append("")

    lines.extend([
        'cd "$APP_DIR"',
        'echo "llamaup layers: $LAYERS"',
        'echo "llamaup command:"',
        'echo "$COMMAND"',
        "",
        "# Write our PID so the start script can gracefully stop us",
        'echo $$ > "$PIDFILE"',
        "",
        'if [ ! -x "$SERVER" ]; then',
        '  echo "Error: server binary not executable: $SERVER" >&2',
        "  exit 1",
        "fi",
        "",
        'if [ ! -f "$MODEL" ]; then',
        '  echo "Error: model not found: $MODEL" >&2',
        "  exit 1",
        "fi",
        "",
        'if [ -n "$MMPROJ" ] && [ ! -f "$MMPROJ" ]; then',
        '  echo "Error: mmproj not found: $MMPROJ" >&2',
        "  exit 1",
        "fi",
        "",
        "# exec the command so it inherits our PID (PIDFILE points to llama-server)",
        'exec bash -lc "exec $COMMAND"',
        "",
    ])

    return "\n".join(lines)


def make_start_script(resolved: dict, runner_remote: str, attach: bool, session: str = "llama", window: str = "llama") -> str:
    user = os.environ.get("USER", "user")
    identity = runtime_identity(session, window)
    pidfile = f"/tmp/llamaup-{user}-{identity}.pid"
    shutdown_timeout = resolved.get("remote", {}).get("shutdown_timeout", 2)
    remote = resolved.get("remote", {})
    model = resolved.get("model", {})
    app_dir = remote.get("app_dir", "")
    server_path = remote.get("server", "")
    model_path = model.get("path", "")
    mmproj = model.get("mmproj") or ""

    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        f"SESSION={shlex.quote(session)}",
        f"WINDOW={shlex.quote(window)}",
        f"RUNNER={shlex.quote(runner_remote)}",
        f"PIDFILE={shlex.quote(pidfile)}",
        f"APP_DIR={shlex.quote(str(app_dir))}",
        f"SERVER={shlex.quote(str(server_path))}",
        f"MODEL={shlex.quote(str(model_path))}",
        f"MMPROJ={shlex.quote(str(mmproj))}",
        f"SHUTDOWN_TIMEOUT={int(shutdown_timeout)}",
        f"ATTACH={'1' if attach else '0'}",
        'TARGET="${SESSION}:${WINDOW}"',
        "",
        "# Step 1: Validate remote paths before changing the running process",
        'if [ ! -d "$APP_DIR" ]; then',
        '  echo "Error: app dir not found: $APP_DIR" >&2',
        "  exit 1",
        "fi",
        "",
        'if [ ! -x "$SERVER" ]; then',
        '  echo "Error: server binary not executable: $SERVER" >&2',
        "  exit 1",
        "fi",
        "",
        'if [ ! -f "$MODEL" ]; then',
        '  echo "Error: model not found: $MODEL" >&2',
        "  exit 1",
        "fi",
        "",
        'if [ -n "$MMPROJ" ] && [ ! -f "$MMPROJ" ]; then',
        '  echo "Error: mmproj not found: $MMPROJ" >&2',
        "  exit 1",
        "fi",
        "",
        "# Step 2: Ensure tmux session and target window exist",
        'if ! tmux has-session -t "$SESSION" 2>/dev/null; then',
        '  tmux new-session -d -s "$SESSION" -n "$WINDOW" "exec bash --norc --noprofile"',
        '  echo "Created tmux session/window: $TARGET"',
        'elif ! tmux list-windows -t "$SESSION" -F "#{window_name}" | grep -Fqx -- "$WINDOW"; then',
        '  tmux new-window -d -t "$SESSION:" -n "$WINDOW" "exec bash --norc --noprofile"',
        '  echo "Created tmux window: $TARGET"',
        "fi",
        "",
        "# Step 3: Gracefully stop old llama-server process",
        'if [ -f "$PIDFILE" ]; then',
        '  OLD_PID=$(cat "$PIDFILE")',
        '  if kill -0 "$OLD_PID" 2>/dev/null; then',
        '    echo "Stopping old llama-server (PID $OLD_PID)..."',
        '    kill -TERM "$OLD_PID"',
        "",
        "    # Wait up to SHUTDOWN_TIMEOUT seconds (poll every 500ms)",
        "    max_checks=$((SHUTDOWN_TIMEOUT * 2))",
        "    checks=0",
        '    while kill -0 "$OLD_PID" 2>/dev/null; do',
        "      if [ $checks -ge $max_checks ]; then",
        '        echo "Process still running after ${SHUTDOWN_TIMEOUT}s, sending SIGKILL..."',
        '        kill -9 "$OLD_PID"',
        "        sleep 1",
        "        break",
        "      fi",
        "      sleep 0.5",
        "      checks=$((checks + 1))",
        "    done",
        '    echo "Old process stopped."',
        "  fi",
        "fi",
        "",
        "# Step 4: Run the new runner in the target window",
        "# Give the old process time to fully release the terminal",
        "sleep 0.5",
        'tmux send-keys -t "$TARGET" "$RUNNER" Enter',
        "# Brief pause so the runner starts before we attach",
        "sleep 1",
        'echo "Started llama-server in tmux target: $TARGET"',
        "",
        "# Step 5: Attach if --attach",
        'if [ "$ATTACH" = "1" ]; then',
        '  tmux select-window -t "$TARGET"',
        '  exec tmux attach-session -t "$SESSION"',
        "fi",
        "",
    ]

    return "\n".join(lines)


def write_file(path: Path, content: str, mode: int = 0o755) -> None:
    try:
        path.write_text(content)
        path.chmod(mode)
    except OSError as exc:
        die(f"could not write {path}: {exc}")


def wait_for_server(host: str, port: int, timeout: int = 40, interval: int = 2) -> bool:
    """Poll llama-server HTTP endpoint until it responds or timeout is reached.

    Runs locally, curls the remote host. Returns True if server became ready.
    """
    import subprocess
    import time

    url = f"http://{host}:{port}"
    start = time.time()
    elapsed = 0

    print(f"Waiting for server at {url} (timeout: {timeout}s)...")

    while elapsed < timeout:
        try:
            result = subprocess.run(
                ["curl", "-sf", "--max-time", "3", url],
                capture_output=True,
                timeout=5,
            )
            if result.returncode == 0:
                print(f"Server ready at {url} ({elapsed:.0f}s)")
                return True
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass

        sleep_time = min(interval, timeout - elapsed)
        if sleep_time <= 0:
            break
        time.sleep(sleep_time)
        elapsed = time.time() - start

    print(f"Warning: server did not respond within {timeout}s", file=sys.stderr)
    return False


def run_remote(resolved: dict, layers_display: str, command: str, attach: bool, no_tmux: bool = False, wait: bool = False, session: str = "llama", window: str = "llama") -> None:
    import subprocess
    import tempfile

    local_cfg = resolved.get("local", {})
    host = local_cfg.get("host_alias", "llama-host")

    user = os.environ.get("USER", "user")
    identity = runtime_identity(session, window)
    runner_remote = f"/tmp/llamaup-run-{user}-{identity}.sh"
    start_remote = f"/tmp/llamaup-start-{user}-{identity}.sh"

    runner_script = make_runner_script(resolved, layers_display, command, session, window)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        runner_local = tmp_path / "llamaup-run.sh"

        write_file(runner_local, runner_script)

        print(f"Uploading scripts to {host}...")
        subprocess.run(["scp", str(runner_local), f"{host}:{runner_remote}"], check=True)
        subprocess.run(["ssh", host, "chmod", "+x", runner_remote], check=True)

        if no_tmux:
            print(f"Running directly on {host} (no tmux)...")
            subprocess.run(["ssh", host, runner_remote], check=True)
            return

        # Tmux path
        start_script = make_start_script(resolved, runner_remote, attach, session, window)
        start_local = tmp_path / "llamaup-start.sh"
        write_file(start_local, start_script)

        subprocess.run(["scp", str(start_local), f"{host}:{start_remote}"], check=True)
        subprocess.run(["ssh", host, "chmod", "+x", start_remote], check=True)

        print(f"Executing start script on {host}...")
        subprocess.run(["ssh", "-tt", host, start_remote], check=True)

        if wait:
            port = resolved.get("server", {}).get("port", 8082)
            # Resolve SSH alias to actual hostname/IP for curl
            try:
                import socket
                real_host = socket.gethostbyname(host)
            except Exception:
                real_host = host
            timeout = resolved.get("remote", {}).get("wait_timeout", 40)
            wait_for_server(real_host, port, timeout=timeout)


def cmd_run(args: argparse.Namespace) -> None:
    """Launch llama-server remotely in tmux."""
    layers = " ".join(args.layers) if args.layers else None

    resolved, sources, expanded = resolve_with_sources(layers, include_base=True)
    apply_cli_overrides_with_sources(resolved, sources, args)

    command = build_command(resolved)
    layers_display = layers or "(default)"

    if getattr(args, "dry", False):
        print(command)
        return

    if getattr(args, "interactive", False):
        should_run = interactive_launch_prompt(layers_display, resolved, sources, expanded, command)
        if not should_run:
            print("Not launching.")
            return

    invocation = " ".join(shlex.quote(a) for a in sys.argv[1:])
    write_local_run_artifacts(layers_display, resolved, command, invocation)

    session = tmux_session_name(resolved)
    window = tmux_window_name(resolved)
    host = resolved.get("local", {}).get("host_alias", "llama-host")
    print(f"{host} [{session}:{window}]: {command}")
    run_remote(resolved, layers_display, command, getattr(args, "attach", False), getattr(args, "no_tmux", False), getattr(args, "wait", False), session, window)


def cmd_paths(args: argparse.Namespace) -> None:
    """Print config and local runtime artifact paths."""
    print(f"SCRIPT_DIR={SCRIPT_DIR}")
    print(f"EXAMPLE_CONFIG_DIR={EXAMPLE_CONFIG_DIR}")
    print(f"CONFIG_DIR={CONFIG_DIR}")
    print(f"CONFIG_FILE={CONFIG_FILE}")
    print(f"ALIASES_FILE={ALIASES_FILE}")
    print(f"MACHINE_FILE={MACHINE_FILE}")
    print(f"PROFILES_DIR={PROFILES_DIR}")
    print(f"STATE_DIR={runtime_state_dir()}")


def zsh_quote(value: str) -> str:
    """Quote a value for use inside single-quoted zsh completion strings."""
    return value.replace("\\", "\\\\").replace("'", "'\\''").replace("[", "\\[").replace("]", "\\]")


def cmd_completions(args: argparse.Namespace) -> None:
    """Emit static shell completions from local config."""
    if args.shell != "zsh":
        die(f"unsupported completion shell: {args.shell}")

    aliases = load_aliases()
    profiles = load_profiles()
    layer_names = sorted(set(aliases.keys()) | set(profiles.keys()))
    commands = [
        "init",
        "list",
        "paths",
        "models",
        "show",
        "explain",
        "preview",
        "run",
        "go",
        "compare",
        "completions",
    ]
    run_commands = {"run", "go", "preview", "show", "explain"}
    global_options = ["--help[show help]"]
    run_options = [
        "--attach[attach to tmux session after starting]",
        "--no-tmux[run directly without tmux]",
        "--wait[wait for server HTTP response]",
        "--session[override tmux session]:session:",
        "--window[override tmux window]:window:",
        "--gpu[apply GPU target]:gpu target:",
        "--ctx[override context size]:tokens:",
        "--kv[override KV cache type]:kv type:",
        "--batch[override prompt batch size]:batch:",
        "--ubatch[override physical micro-batch size]:ubatch:",
        "--cache-ram[override cache RAM MiB]:MiB:",
        "--fit[override fit mode]:fit mode:(on off)",
        "--fitt[override fit thresholds]:thresholds:",
        "--port[override server port]:port:",
        "--vision[enable or set mmproj]:mmproj path:_files",
        "--no-mmproj[disable mmproj]",
        "--mmproj[override mmproj path]:mmproj path:_files",
        "--model[override model path]:model path:_files",
        "--param[set sampling parameter]:key=value:",
        "--set[set config value]:section.key=value:",
        "--jinja[append --jinja]",
        "--reasoning[append reasoning mode]:mode:(on off auto)",
        "--raw[append raw llama.cpp flags]:flags:",
        "--flag[append raw llama.cpp flags]:flags:",
        "--spec[speculative decoding config]:type,count:",
        "--dry[print command and do not launch]",
        "--dry-run[print command and do not launch]",
        "-i[inspect launch interactively]",
        "--interactive[inspect launch interactively]",
    ]
    sampling_options = [f"--{key.replace('_', '-')}[override sampling.{key}]:value:" for key in SAMPLING_FLAGS]
    show_options = [
        "--full[include base config]",
        "--section[show only section]:section:",
        "-s[show only section]:section:",
    ]
    model_options = [
        "--dir[remote models directory]:directory:",
        "--configured-only[only show configured model profiles]",
    ]

    print("#compdef llamaup")
    print()
    print("# Generated by `llamaup completions zsh`. Static and local-only.")
    print("_llamaup_layers=(")
    for name in layer_names:
        print(f"  '{zsh_quote(name)}'")
    print(")")
    print()
    print("_llamaup_commands=(")
    for command in commands:
        print(f"  '{zsh_quote(command)}'")
    print(")")
    print()
    print("_llamaup() {")
    print("  local cmd")
    print()
    print("  if (( CURRENT == 2 )); then")
    print("    _alternative \\")
    print("      'commands:command:compadd -a _llamaup_commands' \\")
    print("      'layers:layer:compadd -a _llamaup_layers'")
    print("    return")
    print("  fi")
    print()
    print("  cmd=${words[2]}")
    print("  if [[ -z $cmd || ${_llamaup_commands[(Ie)$cmd]} -eq 0 ]]; then")
    print("    cmd=run")
    print("  fi")
    print()
    print("  case $cmd in")
    for command in sorted(run_commands):
        options = global_options + run_options + sampling_options
        if command in {"show", "explain"}:
            options += show_options
        print(f"    {command})")
        print("      _arguments -S \\")
        for option in options:
            print(f"        '{zsh_quote(option)}' \\")
        print("        '*:layer:compadd -a _llamaup_layers'")
        print("      ;;")
    print("    list)")
    print("      _arguments -S \\")
    for option in global_options:
        print(f"        '{zsh_quote(option)}' \\")
    print("        '*:search term:compadd -a _llamaup_layers'")
    print("      ;;")
    print("    models)")
    print("      _arguments -S \\")
    for option in global_options + model_options:
        print(f"        '{zsh_quote(option)}' \\")
    print("        '*: : '")
    print("      ;;")
    print("    compare)")
    print("      _arguments -S \\")
    for option in global_options:
        print(f"        '{zsh_quote(option)}' \\")
    print("        '*:layer config:compadd -a _llamaup_layers'")
    print("      ;;")
    print("    completions)")
    print("      _arguments -S \\")
    for option in global_options:
        print(f"        '{zsh_quote(option)}' \\")
    print("        '1:shell:(zsh)'")
    print("      ;;")
    print("    *)")
    print("      _arguments -S \\")
    for option in global_options:
        print(f"        '{zsh_quote(option)}' \\")
    print("        '*: : '")
    print("      ;;")
    print("  esac")
    print("}")
    print()
    print("_llamaup \"$@\"")


# ── Argument parser ───────────────────────────────────────────────────────────


def add_override_args(parser: argparse.ArgumentParser) -> None:
    """Add standard configuration override flags to a parser."""
    parser.add_argument("--gpu", dest="gpu_target", help="Apply GPU target from config/machine.toml")
    parser.add_argument("--session", help="Override tmux session name")
    parser.add_argument("--window", help="Override tmux window name")
    parser.add_argument("--ctx", type=int, help="Override context size")
    parser.add_argument("--kv", help="Override KV cache type (q8_0 or ctk,ctv)")
    parser.add_argument("--batch", type=int, help="Override prompt batch size")
    parser.add_argument("--ubatch", type=int, help="Override physical micro-batch size")
    parser.add_argument("--cache-ram", type=int, help="Override --cache-ram in MiB")
    parser.add_argument("--fit", choices=("on", "off"), help="Override -fit")
    parser.add_argument("--fitt", help="Override -fitt threshold pair, used when --fit on")
    parser.add_argument("--port", type=int, help="Override server port")
    parser.add_argument("--vision", nargs="?", const=True, help="Enable the default Qwen mmproj, or set mmproj path")
    parser.add_argument("--no-mmproj", action="store_true", help="Disable mmproj")
    parser.add_argument("--mmproj", help="Override mmproj path")
    parser.add_argument("--model", help="Override model path")
    for key in SAMPLING_FLAGS:
        parser.add_argument(f"--{key.replace('_', '-')}", dest=key, help=f"Override sampling.{key}")
    parser.add_argument("--param", action="append", help="Set sampling param (key=value)")
    parser.add_argument("--set", action="append", help="Set config value (section.key=value)")
    parser.add_argument("--jinja", action="store_true", help="Append --jinja")
    parser.add_argument("--reasoning", choices=("on", "off", "auto"), help="Append --reasoning mode")
    parser.add_argument("--raw", action="append", help="Append raw flags")
    parser.add_argument("--flag", action="append", help="Append raw llama.cpp flags")
    parser.add_argument("--spec", help="Speculative decoding config (e.g. draft-mtp,2)")


def add_run_control_args(parser: argparse.ArgumentParser, interactive_default: bool = False) -> None:
    """Add flags that control whether a resolved launch actually starts."""
    parser.add_argument("-i", "--interactive", action="store_true", default=interactive_default, help="Inspect launch and choose run/preview/show/explain")
    parser.add_argument("--dry", "--dry-run", action="store_true", dest="dry", help="Print command and do not launch")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Composable TOML profiles for llama.cpp server launches. "
                    "Run writes latest local inspection artifacts to /tmp/llamaup-$USER.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Local run artifacts are written to /tmp/llamaup-$USER/ on every 'run' command."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {APP_VERSION}")
    subparsers = parser.add_subparsers(dest="command")

    init_parser = subparsers.add_parser("init", help="Show config location and example setup command")
    init_parser.add_argument("--force", action="store_true", help=argparse.SUPPRESS)

    list_parser = subparsers.add_parser("list", help="List aliases and profile fragments")
    list_parser.add_argument("terms", nargs="*", help="Filter aliases/fragments by substring")
    subparsers.add_parser("paths", help="Show config and local runtime artifact paths")

    models_parser = subparsers.add_parser("models", help="List configured and remote GGUF model files")
    models_parser.add_argument("--dir", help="Remote models directory")
    models_parser.add_argument("--configured-only", action="store_true", help="Only show configured model profiles")

    show_parser = subparsers.add_parser("show", help="Show resolved config sections")
    show_parser.add_argument("layers", nargs="*", help="Layer names")
    show_parser.add_argument("--full", action="store_true", help="Include base config from config.toml")
    show_parser.add_argument("--section", "-s", action="append", help="Only show these sections")
    add_override_args(show_parser)

    explain_parser = subparsers.add_parser("explain", help="Show effective config with source annotations")
    explain_parser.add_argument("layers", nargs="*", help="Layer names")
    explain_parser.add_argument("--section", "-s", action="append", help="Only show these sections")
    add_override_args(explain_parser)

    preview_parser = subparsers.add_parser("preview", help="Show the exact llama-server command line")
    preview_parser.add_argument("layers", nargs="*", help="Layer names")
    add_override_args(preview_parser)

    run_parser = subparsers.add_parser("run", help="Launch llama-server remotely in tmux")
    run_parser.add_argument("layers", nargs="*", help="Launch llama-server remotely in tmux")
    run_parser.add_argument("--attach", action="store_true", help="Attach to tmux session after starting")
    run_parser.add_argument("--no-attach", action="store_true", default=False, help=argparse.SUPPRESS)  # deprecated no-op
    run_parser.add_argument("--no-tmux", action="store_true", help="Run directly without tmux (foreground)")
    run_parser.add_argument("--wait", action="store_true", help="Wait for server to respond before returning")
    add_run_control_args(run_parser)
    add_override_args(run_parser)

    go_parser = subparsers.add_parser("go", help="Interactive launch; Enter runs")
    go_parser.add_argument("layers", nargs="*", help="Layer names")
    go_parser.add_argument("--attach", action="store_true", help="Attach to tmux session after starting")
    go_parser.add_argument("--no-attach", action="store_true", default=False, help=argparse.SUPPRESS)
    go_parser.add_argument("--no-tmux", action="store_true", help="Run directly without tmux (foreground)")
    go_parser.add_argument("--wait", action="store_true", help="Wait for server to respond before returning")
    add_run_control_args(go_parser, interactive_default=True)
    add_override_args(go_parser)

    compare_parser = subparsers.add_parser("compare", help="Compare multiple configurations")
    compare_parser.add_argument("configs", nargs="+", help="Layer configurations to compare")

    completions_parser = subparsers.add_parser("completions", help="Emit static shell completions")
    completions_parser.add_argument("shell", choices=("zsh",), help="Shell completion format")

    return parser


def normalize_option_like_values(argv: list[str]) -> list[str]:
    """Let --raw/--flag accept values that begin with a dash."""
    options_with_raw_values = {"--raw", "--flag"}
    normalized = [argv[0]]
    i = 1

    while i < len(argv):
        arg = argv[i]
        if arg in options_with_raw_values and i + 1 < len(argv):
            normalized.append(f"{arg}={argv[i + 1]}")
            i += 2
            continue
        normalized.append(arg)
        i += 1

    return normalized


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = build_parser()

    commands = list(parser._subparsers._group_actions[0].choices.keys())  # argparse has no clean public API here
    if len(sys.argv) > 1 and sys.argv[1] not in commands and not sys.argv[1].startswith("-"):
        sys.argv.insert(1, "run")
    sys.argv = normalize_option_like_values(sys.argv)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    if args.command == "init":
        cmd_init(args)
    elif args.command == "list":
        cmd_list(args)
    elif args.command == "paths":
        cmd_paths(args)
    elif args.command == "models":
        cmd_models(args)
    elif args.command == "show":
        cmd_show(args)
    elif args.command == "explain":
        cmd_explain(args)
    elif args.command == "preview":
        cmd_preview(args)
    elif args.command in ("run", "go"):
        cmd_run(args)
    elif args.command == "compare":
        cmd_compare(args)
    elif args.command == "completions":
        cmd_completions(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
