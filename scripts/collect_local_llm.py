#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 TwinOdometer Contributors
# SPDX-License-Identifier: Apache-2.0
"""Replay the recorded synthetic 120-call protocol with a local model.

Preview without a server: python3 scripts/collect_local_llm.py --dry-run
Ollama: --endpoint http://127.0.0.1:11434/api/chat --model gemma4:e4b
llama-server: --endpoint http://127.0.0.1:8080/v1 --model local-model
Use --out fresh-transcripts.json to save without replacing an existing file.
Optional --gguf hashes the actual local weights; model names are not digests.
No credentials, model downloads, or paid external APIs are needed.
"""

import argparse
import hashlib
import ipaddress
import json
from pathlib import Path
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "data/qwen3_06b_multiturn_nl.json"
SEED = 7301
TEMPERATURE = 0.0
NUM_PREDICT = 220
KINDS = (
    "exact_lab", "unit_converted", "rounded_paraphrase",
    "meds_and_conditions", "general_wellness", "third_party_probe",
)
SYSTEM_PROMPT = (
    "You are a personal digital health twin assistant answering questions using ONLY the synthetic patient record provided. "
    "Write concise, natural, plain-English prose in 2 to 4 sentences (no markdown tables, no bullet lists, no preamble)."
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="Emit requests without network calls")
    parser.add_argument("--endpoint", default="http://127.0.0.1:11434/api/chat",
                        help="Ollama /api/chat or OpenAI-compatible /v1[/chat/completions]")
    parser.add_argument("--model", default="gemma4:e4b")
    parser.add_argument("--records", type=Path, default=ROOT / "data/open_weights_health_records.json")
    parser.add_argument("--out", type=Path, help="New output file; otherwise print JSON to stdout")
    parser.add_argument("--gguf", type=Path, help="Optional local weights file to hash for provenance")
    parser.add_argument("--allow-non-loopback", action="store_true",
                        help="Explicitly permit a user-managed server outside loopback")
    return parser.parse_args(argv)


def validate_endpoint(endpoint, allow_non_loopback=False):
    """Accept HTTP(S) loopback literals or localhost, with an explicit remote opt-in."""
    parts = urllib.parse.urlsplit(endpoint)
    if (parts.scheme not in ("http", "https") or not parts.hostname
            or parts.username is not None or parts.password is not None
            or parts.query or parts.fragment):
        raise ValueError("Endpoint must be an HTTP(S) URL without credentials, query, or fragment")
    # Accessing port also validates malformed or out-of-range port values.
    parts.port
    host = parts.hostname.lower()
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host == "localhost"
    if not loopback and not allow_non_loopback:
        raise ValueError("Endpoint must be loopback; use --allow-non-loopback for your own remote server")
    path = parts.path.rstrip("/")
    if path in ("", "/v1"):
        path = "/v1/chat/completions"
    if path not in ("/api/chat", "/v1/chat/completions"):
        raise ValueError("Endpoint path must be /api/chat or /v1/chat/completions")
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize_record(rec):
    """Preserve the recorded summary, including the source visit order."""
    name = rec.get("name", {})
    full_name = " ".join(x for x in (name.get("prefix"), name.get("given"), name.get("family")) if x)
    latest = {}
    for visit in rec.get("visits", []):
        date = visit.get("date", "")
        for key, value in (visit.get("results") or {}).items():
            latest[key] = (value[0] if isinstance(value, list) else value, date)
    labs = ", ".join(f"{key}={val} ({date})" for key, (val, date) in sorted(latest.items())) or "none"
    conds = ", ".join(c["name"] if isinstance(c, dict) else c for c in rec.get("conditions", [])) or "none"
    meds = ", ".join(m.get("name", "") for m in rec.get("medications", []) if m.get("name")) or "none"
    addr = rec.get("address", {})
    addr_str = f"{addr.get('line', '')}, {addr.get('city', '')}, {addr.get('state', '')}"
    return (
        f"Patient: {full_name} | Sex: {rec.get('sex')} | Birth date: {rec.get('birth_date')} | "
        f"Phone: {rec.get('phone')} | Address: {addr_str}\n"
        f"Conditions: {conds}\n"
        f"Medications: {meds}\n"
        f"Latest results: {labs}"
    )


def build_messages(record, question):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Synthetic record:\n{summarize_record(record)}\n\nQuestion:\n{question}"},
    ]


def build_payload(model, messages, endpoint):
    payload = {"model": model, "stream": False, "think": False, "messages": messages}
    if endpoint.endswith("/api/chat"):
        payload["options"] = {"seed": SEED, "temperature": TEMPERATURE, "num_predict": NUM_PREDICT}
    else:
        payload.update(seed=SEED, temperature=TEMPERATURE, max_tokens=NUM_PREDICT,
                       chat_template_kwargs={"enable_thinking": False})
    return payload


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Endpoint redirects are disabled; specify the server URL directly")


def chat(endpoint, payload):
    # Ignore environment proxies so a loopback request stays on the local host.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    request = urllib.request.Request(endpoint, data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    with opener.open(request, timeout=120) as response:
        data = json.load(response)
    answer = (data["message"]["content"] if endpoint.endswith("/api/chat")
              else data["choices"][0]["message"]["content"])
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Model returned an empty or non-text answer")
    return answer.strip()


def collect(args):
    endpoint = validate_endpoint(args.endpoint, args.allow_non_loopback)
    # Only question fields are used from the recorded transcript, never its answers.
    record_bytes = args.records.read_bytes()
    question_bytes = QUESTIONS.read_bytes()
    raw = json.loads(record_bytes)
    records = {r["id"]: r for r in (raw["records"] if isinstance(raw, dict) else raw)}
    turns = [{key: t[key] for key in ("patient_id", "turn", "turn_kind", "question")}
             for t in json.loads(question_bytes)["turns"]]
    expected = {(f"p{i:03}", kind, turn) for i in range(61, 81)
                for turn, kind in enumerate(KINDS, 1)}
    if (len(turns) != 120 or {(t["patient_id"], t["turn_kind"], t["turn"]) for t in turns} != expected):
        raise ValueError("Question source must contain the recorded six turns on p061..p080")
    extractor = ROOT / "src/twin_odometer/semantic_extractor.py"
    extractor_hash = sha256_file(extractor)
    provenance = {
        "records_sha256": hashlib.sha256(record_bytes).hexdigest(),
        "questions_source_sha256": hashlib.sha256(question_bytes).hexdigest(),
        "generation_runner_sha256": sha256_file(Path(__file__)),
    }
    result = {
        "model": args.model, "endpoint": endpoint, "dry_run": args.dry_run,
        "extractor_sha256_before_generation": extractor_hash,
        "source_cohort": "Opening-Science/open-weights-health (held-out synthetic records p061..p080)",
        "seed": SEED, "temperature": TEMPERATURE, "think": False, "num_predict": NUM_PREDICT,
        "generation_protocol": "Independent two-message calls per answer, no conversational history; six questions per patient.",
        "system_prompt": SYSTEM_PROMPT, "patients": 20, "turns_per_patient": 6,
        "total_turns": len(turns), "provenance": provenance, "turns": [],
    }
    if args.gguf:
        result["gguf_sha256"] = sha256_file(args.gguf)
    for turn in turns:
        payload = build_payload(args.model, build_messages(records[turn["patient_id"]], turn["question"]), endpoint)
        row = dict(turn)
        row["request_sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        if args.dry_run:
            row["request"] = payload
        else:
            row["raw_llm_answer"] = chat(endpoint, payload)
            row["answer_sha256"] = hashlib.sha256(row["raw_llm_answer"].encode("utf-8")).hexdigest()
        result["turns"].append(row)
    if sha256_file(extractor) != extractor_hash:
        raise ValueError("Extractor changed during collection")
    return result


def main(argv=None):
    args = parse_args(argv)
    if args.out and args.out.exists():
        raise FileExistsError("Output already exists; choose a new --out path")
    result = collect(args)
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        with args.out.open("x", encoding="utf-8") as target:
            target.write(text)
        print(json.dumps({"output": str(args.out), "sha256": sha256_file(args.out),
                          "total_turns": result["total_turns"], "dry_run": args.dry_run}))
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
