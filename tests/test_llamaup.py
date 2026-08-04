from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import shlex
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_CONFIG = ROOT / "config.example"
os.environ["LLAMAUP_CONFIG_DIR"] = str(EXAMPLE_CONFIG)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


llamaup = load_module(ROOT / "llamaup.py", "llamaup_under_test")


class ConfigEngineTests(unittest.TestCase):
    def test_example_aliases_resolve_and_build(self) -> None:
        aliases = llamaup.load_aliases()

        self.assertEqual({"example", "vision-example"}, set(aliases))
        for name in aliases:
            with self.subTest(alias=name):
                resolved = llamaup.resolve(name)
                self.assertEqual([], llamaup.validate(resolved, die_on_error=False))
                self.assertTrue(llamaup.build_command(resolved))

    def test_later_profiles_override_earlier_profiles(self) -> None:
        resolved = llamaup.resolve("example ctx-16k")

        self.assertEqual(16384, resolved["runtime"]["ctx"])

    def test_cli_overrides_apply_last(self) -> None:
        parser = llamaup.build_parser()
        argv = llamaup.normalize_option_like_values(
            [
                "preview",
                "example",
                "--ctx",
                "32768",
                "--kv",
                "q8_0,q4_0",
                "--param",
                "temp=0.7",
                "--set",
                "server.port=9090",
            ]
        )
        args = parser.parse_args(argv)
        resolved, sources, _ = llamaup.resolve_with_sources("example")

        llamaup.apply_cli_overrides_with_sources(resolved, sources, args)

        self.assertEqual(32768, resolved["runtime"]["ctx"])
        self.assertEqual("q8_0", resolved["kv"]["ctk"])
        self.assertEqual("q4_0", resolved["kv"]["ctv"])
        self.assertEqual(0.7, resolved["sampling"]["temp"])
        self.assertEqual(9090, resolved["server"]["port"])
        self.assertEqual("cli: --ctx", sources[("runtime", "ctx")])

    def test_generated_command_preserves_model_path_as_one_argument(self) -> None:
        resolved = llamaup.resolve("example")
        model_path = "/srv/llama.cpp/models/a model; echo unsafe.gguf"
        resolved["model"]["path"] = model_path

        tokens = shlex.split(llamaup.build_command(resolved))

        self.assertEqual(model_path, tokens[tokens.index("-m") + 1])

    def test_alias_cycles_are_rejected(self) -> None:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
            llamaup.resolve_aliases(["a"], {"a": ["b"], "b": ["a"]})

        self.assertIn("a -> b -> a", stderr.getvalue())

    def test_deep_merge_does_not_mutate_inputs(self) -> None:
        base = {"runtime": {"ctx": 8192, "batch": 512}}
        override = {"runtime": {"ctx": 16384}}

        merged = llamaup.deep_merge(base, override)

        self.assertEqual({"runtime": {"ctx": 16384, "batch": 512}}, merged)
        self.assertEqual({"runtime": {"ctx": 8192, "batch": 512}}, base)


class CliSmokeTests(unittest.TestCase):
    def run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env["LLAMAUP_CONFIG_DIR"] = str(EXAMPLE_CONFIG)
        return subprocess.run(
            [sys.executable, str(ROOT / "llamaup.py"), *args],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )

    def test_version(self) -> None:
        result = self.run_cli("--version")

        self.assertEqual("llamaup.py 0.1.0", result.stdout.strip())

    def test_list(self) -> None:
        result = self.run_cli("list")

        self.assertIn("example", result.stdout)
        self.assertNotIn("mtp-128k-solo", result.stdout)

    def test_preview_is_local_only(self) -> None:
        result = self.run_cli("preview", "example")

        self.assertIn("/srv/llama.cpp/build/bin/llama-server", result.stdout)
        self.assertIn("/srv/llama.cpp/models/example-model.gguf", result.stdout)


class HelperConfigTests(unittest.TestCase):
    def test_example_helper_configs_load(self) -> None:
        cases = [
            ("copy-models.py", "copy_models_under_test"),
            ("delete-models.py", "delete_models_under_test"),
            ("download-models.py", "download_models_under_test"),
        ]

        for filename, module_name in cases:
            with self.subTest(helper=filename):
                module = load_module(ROOT / "bin" / filename, module_name)
                config = module.load_config(module.DEFAULT_CONFIG)
                self.assertTrue(config)


if __name__ == "__main__":
    unittest.main()
