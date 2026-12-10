"""Exercise the real wrappers with Docker/SGLang doubles; no GPU required."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class LaunchProfileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.project = self.directory / "project"
        self.project.mkdir()
        for name in ("run.sh", "entrypoint.sh", ".env.example"):
            shutil.copy2(ROOT / name, self.project / name)
        self.bin = self.directory / "bin"
        self.bin.mkdir()
        for command in ("docker", "sglang"):
            executable = self.bin / command
            executable.write_text(
                f"#!{shutil.which('python3')}\n"
                "import json, os, sys\n"
                "from pathlib import Path\n"
                "args = sys.argv[1:]\n"
                "capture = Path(os.environ['CAPTURE'])\n"
                "command = Path(sys.argv[0]).name\n"
                "if command == 'docker' and args[:2] == ['image', 'inspect']:\n"
                "    print(os.environ.get('WRAPPER_IMAGE_INFO', 'sha256:wrapper-test 1'))\n"
                "elif args[:1] == ['rm']:\n"
                "    capture.with_suffix('.removed').touch()\n"
                "else:\n"
                "    capture.write_text(json.dumps(args))\n"
                "    metadata = {name: os.environ.get(name) for name in "
                "('API_KEY', 'ADMIN_API_KEY', 'HF_TOKEN')}\n"
                "    if command == 'sglang' and '--config' in args:\n"
                "        config = Path(args[args.index('--config') + 1])\n"
                "        metadata['auth'] = json.loads(config.read_text())\n"
                "        metadata['auth_mode'] = config.stat().st_mode & 0o777\n"
                "        token = os.environ.get('HF_TOKEN_PATH')\n"
                "        metadata['hf_token_file'] = Path(token).read_text() if token else None\n"
                "    capture.with_suffix(f'.{command}.json').write_text(json.dumps(metadata))\n"
            )
            executable.chmod(0o755)
        self.capture = self.directory / "args.json"
        self.environment = {
            "PATH": f"{self.bin}:{os.defpath}",
            "HOME": str(self.directory),
            "CAPTURE": str(self.capture),
        }

    def launch(self, profile=""):
        (self.project / ".env").write_text("API_KEY=wrapper-test-only\n" + profile)
        result = subprocess.run(
            ["bash", "run.sh"], cwd=self.project, env=self.environment,
            capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        docker_args = json.loads(self.capture.read_text())
        container_environment = dict(self.environment)
        for index, value in enumerate(docker_args):
            if value == "-e":
                name, setting = docker_args[index + 1].split("=", 1)
                container_environment[name] = setting
        # Simulate the read-only bind mount by substituting the host file path.
        target = container_environment["SGLANG_SECRETS_FILE"]
        mount = next(arg for arg in docker_args if f",target={target},readonly" in arg)
        self.credentials_file = Path(mount.split("source=", 1)[1].split(",target=", 1)[0])
        container_environment["SGLANG_SECRETS_FILE"] = str(self.credentials_file)
        log = self.directory / "entrypoint.log"
        with log.open("w") as output:
            result = subprocess.run(
                ["bash", "entrypoint.sh"], cwd=self.project,
                env=container_environment, stdout=output, stderr=subprocess.STDOUT, timeout=10,
            )
        self.launch_log = log.read_text()
        self.assertEqual(result.returncode, 0, self.launch_log)
        self.docker_metadata = json.loads(self.capture.with_suffix(".docker.json").read_text())
        self.sglang_metadata = json.loads(self.capture.with_suffix(".sglang.json").read_text())
        return docker_args, json.loads(self.capture.read_text())

    def test_optional_profile_end_to_end(self):
        example = (ROOT / ".env.example").read_text()
        block = example.split("# Optional NVIDIA Qwen3.8 Flash Next NVFP4 / NEXTN profile.", 1)[1]
        profile = "\n".join(
            line[2:] for line in block.splitlines()
            if line.startswith("# ") and "=" in line
            and line[2:].split("=", 1)[0].replace("_", "").isalnum()
        )
        nvme = self.directory / "local nvme"
        profile += f"\nPLE_OFFLOAD_HOST_DIR='{nvme}'\n"
        docker, args = self.launch(profile)
        expected = {
            "--model-path": "nvidia/Qwen3.8-Flash-Next-NVFP4",
            "--tp-size": "1", "--moe-runner-backend": "flashinfer_cutlass",
            "--fp4-gemm-backend": "flashinfer_cutlass", "--page-size": "64",
            "--chunked-prefill-size": "4096", "--context-length": "262144",
            "--speculative-algo": "NEXTN", "--speculative-num-steps": "3",
            "--speculative-eagle-topk": "1", "--speculative-num-draft-tokens": "4",
            "--max-running-requests": "8", "--max-mamba-cache-size": "40",
            "--reasoning-parser": "qwen3", "--mem-fraction-static": "0.85",
            "--host": "0.0.0.0", "--port": "30000",
            "--ple-offload-backend": "file", "--ple-offload-dir": "/app/ple",
        }
        for flag, value in expected.items():
            self.assertEqual(args[args.index(flag) + 1], value, flag)
        self.assertIn("--ple-offload-embedding", args)
        for flag in ("--sleep-on-idle", "--tool-call-parser", "--mamba-radix-cache-strategy"):
            self.assertNotIn(flag, args)
        self.assertIn("0.0.0.0:30000:30000", docker)
        self.assertIn(f"type=bind,source={nvme},target=/app/ple", docker)
        self.assertIn("--rm", docker)

    def test_hermes_spark_profile(self):
        example = (ROOT / ".env.example").read_text()
        block = example.split("# Hermes Agent on one DGX Spark", 1)[1].split("\n\n", 1)[0]
        profile = "\n".join(line[2:] for line in block.splitlines()
                            if line.startswith("# ") and "=" in line)
        docker, args = self.launch(profile)
        self.assertEqual(docker[docker.index("--device") + 1], "nvidia.com/gpu=all")
        self.assertNotIn("--gpus", docker)
        self.assertIn("127.0.0.1:30000:30000", docker)
        for flag, value in {
            "--served-model-name": "ai-core", "--context-length": "262144",
            "--speculative-algo": "DFLASH", "--speculative-num-draft-tokens": "8",
            "--mamba-full-memory-ratio": "1.86", "--tool-call-parser": "qwen3_coder",
        }.items():
            self.assertEqual(args[args.index(flag) + 1], value, flag)
        self.assertNotIn("--max-running-requests", args)
        self.assertNotIn("--max-queued-requests", args)

    def test_qwen4_cli_profile_end_to_end(self):
        example = (ROOT / ".env.example").read_text()
        block = example.split('# SGLANG_ARGS="\n', 1)[1].split('\n# "\n', 1)[0]
        profile = 'SGLANG_ARGS="\n' + "\n".join(
            line.removeprefix("# ") for line in block.splitlines()
        ) + '\n"\n'
        docker, args = self.launch(
            profile + "HTTP_PORT=30000\nPUBLISH_PORT=31000\nADMIN_API_KEY=admin-test-only\n"
            "MODEL_PATH=legacy-model\nKV_CACHE_DTYPE=legacy-value\n"
        )
        self.assertIn("0.0.0.0:31000:30000", docker)
        self.assertEqual(args, [
            "serve", "--model-path", "RadixArk/Qwen4-35B-A3B-NVFP4",
            "--trust-remote-code", "--tp", "1", "--no-ple-offload-embedding",
            "--mem-fraction-static", "0.65", "--qsa-indexer-dtype", "fp8_e4m3",
            "--linear-attn-prefill-backend", "flashinfer",
            "--linear-attn-decode-backend", "flashinfer",
            "--mamba-ssm-dtype", "bfloat16", "--speculative-algorithm", "NEXTN",
            "--speculative-num-steps", "3", "--speculative-eagle-topk", "1",
            "--speculative-num-draft-tokens", "4", "--reasoning-parser", "qwen4",
            "--tool-call-parser", "qwen4", "--host", "0.0.0.0", "--port", "30000",
            "--config", args[-1],
        ])
        self.assertEqual(self.sglang_metadata["auth"]["admin-api-key"], "admin-test-only")

    def test_cli_options_preserve_quoted_values(self):
        _, args = self.launch(
            'SGLANG_ARGS="--model-path \'/app/models/My Model\' ' + "\\\n"
            '  --served-model-name \'custom *\'"\n'
        )
        self.assertEqual(args[1:5], [
            "--model-path", "/app/models/My Model", "--served-model-name", "custom *",
        ])

    def test_invalid_cli_options_abort_before_sglang(self):
        for options, message in (
            ("--model-path 'unclosed", "Invalid SGLANG_ARGS"),
            ("--model-path model --port=9000", "wrapper manages --port"),
            ("--model-path model --api-key override", "wrapper manages --api-key"),
            ("--model-path model --api-ke override", "wrapper manages --api-ke"),
            ("--model-path model --config other.yaml", "wrapper manages --config"),
            ("--model-path model --admin-api-ke override", "wrapper manages --admin-api-ke"),
            ("--model-path model --config=/tmp/user.yaml", "wrapper manages --config"),
            ("   ", "must contain a valid list"),
        ):
            with self.subTest(options=options):
                result = subprocess.run(
                    ["bash", "entrypoint.sh"], cwd=self.project,
                    env=dict(self.environment, HTTP_PORT="8080", SGLANG_ARGS=options),
                    capture_output=True, text=True, timeout=10,
                )
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(message, result.stderr)
                self.assertFalse(self.capture.exists())

    def test_credentials_use_private_files_and_stay_out_of_argv_and_environment(self):
        docker, args = self.launch("ADMIN_API_KEY='admin$! with spaces'\nHF_TOKEN=hf_test_only\n")
        self.assertEqual(self.credentials_file.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.credentials_file.parent.stat().st_mode & 0o777, 0o700)
        self.assertTrue(any("target=/run/qwen36-sglang.secrets,readonly" in arg for arg in docker))
        self.assertEqual(self.sglang_metadata["auth_mode"], 0o600)
        self.assertEqual(self.sglang_metadata["auth"], {
            "api-key": "wrapper-test-only",
            "admin-api-key": "admin$! with spaces",
        })
        self.assertEqual(self.sglang_metadata["hf_token_file"], "hf_test_only")
        for name in ("API_KEY", "ADMIN_API_KEY", "HF_TOKEN"):
            self.assertIsNone(self.docker_metadata[name])
            self.assertIsNone(self.sglang_metadata[name])
            self.assertFalse(any(arg.startswith(f"{name}=") for arg in docker))
        for value in ("wrapper-test-only", "admin$! with spaces", "hf_test_only"):
            self.assertNotIn(value, " ".join(docker + args) + self.launch_log)
        self.assertNotIn("--api-key", args)
        self.assertNotIn("--admin-api-key", args)

    def test_old_wrapper_image_is_rejected_before_removing_container(self):
        (self.project / ".env").write_text("API_KEY=wrapper-test-only\n")
        result = subprocess.run(
            ["bash", "run.sh"], cwd=self.project,
            env=dict(self.environment, WRAPPER_IMAGE_INFO="sha256:old-wrapper"),
            capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("with ./install.sh", result.stderr)
        self.assertFalse(self.capture.with_suffix(".removed").exists())
        self.assertFalse(self.capture.exists())

    def test_failed_credentials_mount_aborts_before_sglang(self):
        result = subprocess.run(
            ["bash", "entrypoint.sh"], cwd=self.project,
            env=dict(self.environment, HTTP_PORT="8080", SGLANG_ARGS="--model-path model",
                     SGLANG_SECRETS_FILE=str(self.directory / "missing")),
            capture_output=True, text=True, timeout=10,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.capture.exists())

    def test_default_profile_does_not_enable_new_flags(self):
        docker, args = self.launch()
        self.assertEqual(args[args.index("--model-path") + 1], "nvidia/Qwen3.6-35B-A3B-NVFP4")
        for flag in ("--fp4-gemm-backend", "--page-size", "--max-mamba-cache-size",
                     "--ple-offload-embedding", "--ple-offload-backend", "--ple-offload-dir"):
            self.assertNotIn(flag, args)
        self.assertEqual(docker[docker.index("--gpus") + 1], "all")
        self.assertEqual(args[args.index("--max-running-requests") + 1], "8")
        self.assertEqual(args[args.index("--max-queued-requests") + 1], "12")
        self.assertEqual(self.sglang_metadata["auth"]["admin-api-key"], "wrapper-test-only")
        self.assertIsNone(self.sglang_metadata["hf_token_file"])
        self.assertNotIn("target=/app/ple", " ".join(docker))

    def test_disabled_ple_ignores_directory_and_backend(self):
        docker, args = self.launch(
            "PLE_OFFLOAD_EMBEDDING=0\nPLE_OFFLOAD_BACKEND=file\n"
            "PLE_OFFLOAD_DIR=/app/ple\nPLE_OFFLOAD_HOST_DIR=/unused\n"
            "SGLANG_CACHE_DIR=/app/models/sglang\n"
        )
        self.assertNotIn("--ple-offload-dir", args)
        self.assertNotIn("--ple-offload-backend", args)
        self.assertNotIn("target=/app/ple", " ".join(docker))
        self.assertIn("SGLANG_CACHE_DIR=/app/models/sglang", docker)

    def test_invalid_mount_is_rejected_before_docker(self):
        (self.project / ".env").write_text(
            "API_KEY=wrapper-test-only\nPLE_OFFLOAD_EMBEDDING=1\n"
            "PLE_OFFLOAD_HOST_DIR=relative/path\n"
        )
        result = subprocess.run(
            ["bash", "run.sh"], cwd=self.project, env=self.environment,
            capture_output=True, text=True, timeout=10,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("must be absolute", result.stderr)
        self.assertFalse(self.capture.exists())


if __name__ == "__main__":
    unittest.main()
