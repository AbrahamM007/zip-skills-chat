#!/usr/bin/env python3
"""Run a local chat session with one Qwen model and a ZIP of LoRA skills."""

import argparse
import codecs
import json
import os
import re
import tempfile
import time
from pathlib import Path

from adapter_zip import chat_prompt, swap_and_generate, worker_session


GENERAL = "You are a helpful offline assistant. Give clear, concise answers."
PROMPT_LIMIT = 850
HISTORY_TURNS = 32
ROUTES = {
    "routing": r"^(?:route (?:this|my)|(?:what|which) (?:support )?queue\b|"
               r"(?:what(?:'s| is) the )?routing code\b)",
    "priority": r"^(?:prioriti[sz]e (?:this|my)|(?:what|which) (?:incident )?(?:priority|severity)\b|"
                r"(?:what(?:'s| is) the )?priority code\b)",
}
FOLLOW_UP = re.compile(r"^(?:what (?:if|about)|how about|and if)\b\s*", re.I)


def render_general(turns, message):
    pending = ""
    base = chat_prompt(GENERAL, message)
    if len(base.encode()) > PROMPT_LIMIT:
        raise ValueError("Message is too long for this model's chat context.")
    for turn in reversed(turns):
        previous = (
            f"<|im_start|>user\n{turn['user']}<|im_end|>\n"
            f"<|im_start|>assistant\n{turn['assistant']}<|im_end|>\n"
        )
        if len((base + previous + pending).encode()) > PROMPT_LIMIT:
            break
        pending = previous + pending
    system, user = base.split("<|im_start|>user", 1)
    return system + pending + "<|im_start|>user" + user


def read_state(path):
    if not path.exists():
        return {"turns": [], "override": None}
    return json.loads(path.read_text(encoding="utf-8"))


def save_state(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", delete=False
    ) as output:
        temporary = Path(output.name)
        try:
            json.dump(state, output, ensure_ascii=False)
            output.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def select_skill(message, override, previous, skills):
    if override:
        return override
    for skill, pattern in ROUTES.items():
        if skill in skills and re.search(pattern, message, re.I):
            return skill
    if previous in skills and FOLLOW_UP.match(message):
        return previous
    return "chat"


def reply(state, skills, message, worker, archive, buffer, active, log, stream):
    turns = state["turns"]
    previous = turns[-1]["skill"] if turns else None
    skill = select_skill(message, state["override"], previous, skills)
    if skill == "chat":
        target = None
        prompt = render_general(turns, message)
    else:
        spec = skills[skill]
        target = spec["adapter"].removesuffix(".gguf")
        request = message
        if ":" in message and re.search(ROUTES.get(skill, r"(?!)"), message, re.I):
            request = message.split(":", 1)[1].strip() or message
        elif skill == previous:
            request = FOLLOW_UP.sub("", message) or message
        prompt = chat_prompt(spec["system"], request)
        if len(prompt.encode()) > PROMPT_LIMIT:
            raise ValueError("Message is too long for this skill's chat context.")

    started = time.monotonic()
    first_ms = None
    utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def on_piece(piece):
        nonlocal first_ms
        text = utf8.decode(piece)
        if text:
            if first_ms is None:
                first_ms = (time.monotonic() - started) * 1000
            if stream:
                print(text, end="", flush=True)

    row = swap_and_generate(worker, archive, buffer, active, target, prompt, log, on_piece)
    if stream:
        print(utf8.decode(b"", final=True), flush=True)
    elapsed = (time.monotonic() - started) * 1000
    answer = row["response"]
    turns.append({"user": message, "assistant": answer, "skill": skill})
    del turns[:-HISTORY_TURNS]
    decoded_ms = elapsed - first_ms if first_ms is not None else 0
    row.update({
        "event": "response", "skill": skill, "user": message,
        "worker_pid": worker.pid, "visible_first_token_ms": round(first_ms, 2) if first_ms else None,
        "total_reply_ms": round(elapsed, 2), "decode_tokens_per_s":
        round(1000 * (row["tokens"] - 1) / decoded_ms, 2) if row["tokens"] > 1 and decoded_ms > 0 else None,
    })
    return row, target


def run(args):
    state = read_state(args.history)
    args.worker_flags = ["--stream", str(args.max_tokens)]

    def emit(event, fallback):
        print(json.dumps(event) if args.json else fallback, flush=True)

    with worker_session(args) as (worker, archive, buffer, header):
        skills = json.loads(archive.read("manifest.json"))["skills"]
        if any(not spec["adapter"].endswith(".gguf") or spec["adapter"] not in archive.namelist()
               for spec in skills.values()):
            raise ValueError("The ZIP catalog references a missing or invalid adapter.")
        emit(header | {"event": "ready", "saved_turns": len(state["turns"])},
             "Offline chat ready. /skill routing, /skill priority, /skill chat, /auto, /reset, /quit")
        active = None
        while True:
            try:
                message = input("" if args.json else "You: ").strip()
            except EOFError:
                break
            if not message:
                continue
            if message == "/quit":
                break
            if message.startswith("/"):
                target = message.removeprefix("/skill ").strip()
                if message == "/reset":
                    state = {"turns": [], "override": None}
                elif message == "/auto":
                    state["override"] = None
                elif message.startswith("/skill ") and (target == "chat" or target in skills):
                    state["override"] = target
                else:
                    emit({"event": "error", "message": "Unknown command or skill."},
                         "Unknown command or skill.")
                    continue
                save_state(args.history, state)
                emit({"event": "command", "command": message, "override": state["override"]},
                     f"Mode: {state['override'] or 'automatic'}")
                continue
            try:
                row, active = reply(state, skills, message, worker, archive, buffer, active,
                                    args.log, stream=not args.json)
            except ValueError as error:
                emit({"event": "error", "message": str(error)}, str(error))
                continue
            save_state(args.history, state)
            if args.json:
                emit(row, "")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("worker", "model", "libs", "archive"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--history", type=Path, default=Path("chat-history.json"))
    parser.add_argument("--log", type=Path, default=Path("offline-worker.log"))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, choices=range(1, 129), default=128, metavar="1–128")
    parser.add_argument("--json", action="store_true", help="Emit JSON events for line-oriented input")
    options = parser.parse_args()
    if options.threads < 1:
        parser.error("--threads must be positive.")
    run(options)
