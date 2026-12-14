# SPDX-FileCopyrightText: 2026 TwinOdometer Contributors
# SPDX-License-Identifier: Apache-2.0
"""Public collection protocol, offline preview, and local HTTP transport checks."""
import ast
import contextlib
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import urllib.error

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/collect_local_llm.py"
spec = importlib.util.spec_from_file_location("collect_local_llm", SCRIPT)
collector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collector)


class CollectionTests(unittest.TestCase):
    def test_argument_defaults_and_overrides(self):
        args = collector.parse_args([])
        self.assertFalse(args.dry_run)
        self.assertEqual(args.model, "gemma4:e4b")
        self.assertEqual(args.records, ROOT / "data/open_weights_health_records.json")
        self.assertIsNone(args.out)
        self.assertFalse(args.allow_non_loopback)
        args = collector.parse_args(["--dry-run", "--endpoint", "http://[::1]:8080/v1",
                                     "--model", "local", "--records", "cohort.json",
                                     "--out", "fresh.json", "--gguf", "weights.gguf",
                                     "--allow-non-loopback"])
        self.assertTrue(args.dry_run)
        self.assertTrue(args.allow_non_loopback)
        self.assertEqual((args.model, args.records, args.out, args.gguf),
                         ("local", Path("cohort.json"), Path("fresh.json"), Path("weights.gguf")))
        self.assertEqual(args.endpoint, "http://[::1]:8080/v1")

    def test_prompt_summary_and_two_messages(self):
        record = {"name": {"prefix": "Ms", "given": "Sample", "family": "Person"},
                  "sex": "female", "birth_date": "1980-01-01", "phone": "555",
                  "address": {"line": "1 Example St", "city": "Test", "state": "MA"},
                  "conditions": [{"name": "synthetic condition"}],
                  "medications": [{"name": "synthetic medication"}],
                  "visits": [{"date": "2025-01-01", "results": {"glucose": [100, "code"]}},
                             {"date": "2026-01-01", "results": {"glucose": [90, "code"]}}]}
        expected = (
            "Patient: Ms Sample Person | Sex: female | Birth date: 1980-01-01 | "
            "Phone: 555 | Address: 1 Example St, Test, MA\n"
            "Conditions: synthetic condition\nMedications: synthetic medication\n"
            "Latest results: glucose=90 (2026-01-01)"
        )
        self.assertEqual(collector.summarize_record(record), expected)
        self.assertEqual(collector.build_messages(record, "What changed?"), [
            {"role": "system", "content": collector.SYSTEM_PROMPT},
            {"role": "user", "content": f"Synthetic record:\n{expected}\n\nQuestion:\nWhat changed?"}])

    def test_dry_run_is_deterministic_and_never_uses_network_or_answers(self):
        with patch.object(socket, "socket", side_effect=AssertionError("Unexpected network")):
            first = collector.collect(collector.parse_args(["--dry-run"]))
            second = collector.collect(collector.parse_args(["--dry-run"]))
        self.assertEqual(first, second)
        self.assertEqual((first["seed"], first["temperature"], first["think"]), (7301, 0.0, False))
        self.assertEqual(first["total_turns"], 120)
        self.assertEqual({r["patient_id"] for r in first["turns"]}, {f"p{i:03}" for i in range(61, 81)})
        for row in first["turns"]:
            self.assertNotIn("raw_llm_answer", row)
            request = row["request"]
            self.assertEqual([m["role"] for m in request["messages"]], ["system", "user"])
            self.assertEqual(request["options"], {"seed": 7301, "temperature": 0.0, "num_predict": 220})
            self.assertFalse(request["think"])
            self.assertEqual(row["turn_kind"], collector.KINDS[row["turn"] - 1])
            self.assertEqual(row["request_sha256"],
                             hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest())
        self.assertEqual(first["provenance"]["records_sha256"],
                         hashlib.sha256(collector.parse_args([]).records.read_bytes()).hexdigest())

    def test_loopback_endpoints(self):
        for url in ("http://127.0.0.1:11434/api/chat", "http://127.2.3.4:8080/v1",
                    "http://localhost:8080/v1/chat/completions", "http://[::1]:8080/v1"):
            with self.subTest(url=url):
                self.assertTrue(collector.validate_endpoint(url).endswith(("/api/chat", "/v1/chat/completions")))

    def test_non_loopback_requires_explicit_override(self):
        for url in ("https://example.com/v1", "http://192.168.1.10:8080/v1",
                    "http://0.0.0.0:8080/v1", "http://localhost.example.com/v1"):
            with self.subTest(url=url):
                with self.assertRaisesRegex(ValueError, "loopback"):
                    collector.validate_endpoint(url)
                self.assertTrue(collector.validate_endpoint(url, True).endswith("/v1/chat/completions"))

    def test_malformed_endpoints_rejected_even_with_override(self):
        for url in ("file:///tmp/model", "ftp://127.0.0.1/v1", "http://user:pass@localhost/v1",
                    "http://localhost/v1?key=secret", "http://localhost/v1#fragment",
                    "http://localhost:99999/v1", "http://localhost/unrelated"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                collector.validate_endpoint(url, True)

    def test_remote_rejected_before_network(self):
        args = collector.parse_args(["--endpoint", "https://example.com/v1"])
        with patch.object(collector, "chat", side_effect=AssertionError("Unexpected network")):
            with self.assertRaisesRegex(ValueError, "loopback"):
                collector.collect(args)

    def test_openai_payload_keeps_recorded_parameters(self):
        payload = collector.build_payload("local", collector.build_messages({}, "Question"),
                                          "http://127.0.0.1:8080/v1/chat/completions")
        self.assertEqual((payload["seed"], payload["temperature"], payload["max_tokens"]), (7301, 0.0, 220))
        self.assertFalse(payload["think"])
        self.assertFalse(payload["chat_template_kwargs"]["enable_thinking"])
        self.assertFalse(payload["stream"])
        self.assertNotIn("options", payload)

    def test_local_http_both_api_formats_and_redirect_refusal(self):
        received = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                received.append((self.path, payload))
                if payload["model"] == "redirect":
                    self.send_response(307)
                    self.send_header("Location", "https://example.com/v1/chat/completions")
                    self.end_headers()
                    return
                response = ({"message": {"content": " Local answer. "}} if self.path == "/api/chat"
                            else {"choices": [{"message": {"content": " Local answer. "}}]})
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(response).encode())

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                for path in ("/api/chat", "/v1/chat/completions"):
                    endpoint = f"http://127.0.0.1:{server.server_port}{path}"
                    payload = collector.build_payload("local", collector.build_messages({}, "Question"), endpoint)
                    # Proxy discovery must never be consulted by this transport.
                    with patch("urllib.request.getproxies", side_effect=AssertionError("Proxy discovery")):
                        self.assertEqual(collector.chat(endpoint, payload), "Local answer.")
                    self.assertEqual(received[-1], (path, payload))
                payload["model"] = "redirect"
                with self.assertRaisesRegex(ValueError, "redirects are disabled"):
                    collector.chat(endpoint, payload)
                self.assertEqual(len(received), 3)
            finally:
                server.shutdown()
                thread.join(timeout=5)

    def test_collection_keeps_calls_independent_and_logs_real_answers(self):
        args = collector.parse_args([])
        with patch.object(collector, "chat", return_value="Fresh local answer.") as chat:
            result = collector.collect(args)
        self.assertEqual(chat.call_count, 120)
        for call, row in zip(chat.call_args_list, result["turns"]):
            self.assertEqual(len(call.args[1]["messages"]), 2)
            self.assertNotIn("Fresh local answer.", json.dumps(call.args[1]))
            self.assertEqual(row["raw_llm_answer"], "Fresh local answer.")
            self.assertEqual(row["answer_sha256"], hashlib.sha256(b"Fresh local answer.").hexdigest())
        self.assertNotIn("gguf_sha256", result)

    def test_optional_weights_hash_is_measured(self):
        with tempfile.TemporaryDirectory() as td:
            weights = Path(td) / "sample.gguf"
            weights.write_bytes(b"test weights")
            result = collector.collect(collector.parse_args(["--dry-run", "--gguf", str(weights)]))
        self.assertEqual(result["gguf_sha256"], hashlib.sha256(b"test weights").hexdigest())

    def test_output_hash_and_refusal_to_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "preview.json"
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(collector.main(["--dry-run", "--out", str(out)]), 0)
            self.assertEqual(json.loads(stdout.getvalue())["sha256"], hashlib.sha256(out.read_bytes()).hexdigest())
            before = out.read_bytes()
            with patch.object(collector, "collect", side_effect=AssertionError("Collection started")):
                with self.assertRaises(FileExistsError):
                    collector.main(["--out", str(out)])
            self.assertEqual(out.read_bytes(), before)

    def test_generation_runner_is_existing_public_tracked_path(self):
        provenance = json.loads((ROOT / "data/provenance.json").read_text())
        runner = provenance["gemma4_blind_evaluation"]["generation_runner"]
        self.assertEqual(runner, "scripts/collect_local_llm.py")
        self.assertTrue((ROOT / runner).is_file())
        if (ROOT / ".git").exists():
            tracked = subprocess.run(["git", "ls-files", "--error-unmatch", "--", runner],
                                     cwd=ROOT, capture_output=True, text=True, timeout=10)
            self.assertEqual(tracked.returncode, 0, tracked.stderr)

    def test_real_cli_preview_without_site_packages(self):
        command = [sys.executable, "-B", "-S", str(SCRIPT), "--dry-run"]
        first = subprocess.run(command, cwd=ROOT.parent, capture_output=True, check=True, timeout=15)
        second = subprocess.run(command, cwd=ROOT.parent, capture_output=True, check=True, timeout=15)
        self.assertEqual(first.stdout, second.stdout)
        self.assertEqual(first.stderr, b"")
        self.assertEqual(json.loads(first.stdout)["total_turns"], 120)

    def test_collector_is_python310_stdlib_only(self):
        tree = ast.parse(SCRIPT.read_text(), feature_version=(3, 10))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module]
            else:
                continue
            for name in names:
                self.assertIn(name.split(".")[0], sys.stdlib_module_names)


if __name__ == "__main__":
    unittest.main()
