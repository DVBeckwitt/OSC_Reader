import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name):
    script_path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SecretScanScriptTests(unittest.TestCase):
    def test_scan_reports_paths_without_echoing_secret_values(self):
        secret_scan = _load_script("secret_scan")

        with tempfile.TemporaryDirectory() as tmpdir:
            secret_path = Path(tmpdir) / "leak.txt"
            fake_token = "ghp_" + "1234567890abcdefghijklmnopqrstuvwxyz"
            secret_path.write_text(
                f"token = {fake_token}\n",
                encoding="utf-8",
            )

            findings = secret_scan.scan_paths([secret_path], root=Path(tmpdir))

        self.assertEqual([finding.path for finding in findings], ["leak.txt"])
        self.assertEqual(findings[0].rule_id, "github-token")
        self.assertNotIn(fake_token, secret_scan.format_findings(findings))


class ValidationScriptTests(unittest.TestCase):
    def test_default_validation_commands_match_documented_gate(self):
        validate = _load_script("validate")

        command_names = [command.name for command in validate.build_commands(include_build=True)]

        self.assertEqual(
            command_names,
            [
                "tests",
                "compile",
                "ruff",
                "mypy",
                "whitespace",
                "secret-scan",
                "build",
            ],
        )

    def test_cli_only_runs_selected_validation_command(self):
        result = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "validate.py"),
                "--only",
                "secret-scan",
            ],
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )

        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn("secret-scan", result.stdout)


if __name__ == "__main__":
    unittest.main()
