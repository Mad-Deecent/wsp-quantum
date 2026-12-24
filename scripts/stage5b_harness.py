#!/usr/bin/env python3
"""Stage 5B Gateway Harness: Tooled Zero-Reference Exp-8 WSP Rerun with Local qwen4-35b-a3b."""
import json
import os
import re
import time
import urllib.error
import urllib.request
import uuid

S5B_DIR = "./work/stage5b"
RPC_DIR = os.path.join(S5B_DIR, "rpc")

SYSTEM_PROMPT = """You are a Weight-Space Programming (WSP) researcher running on local qwen4-35b-a3b performing a zero-gradient, zero-reference-model MIT Exp-8 intervention on DeepSeek-R1-Distill-Qwen-1.5B (28 layers, hidden=1536, inter=8960).

BASELINE PROBLEM (24-item practice set of GPQA-Diamond + UGPhysics-QM):
- Accuracy is 4.2% (1/24): 75% hit max_new_tokens, 46% get trapped in verbatim "Wait, maybe... / Wait, no..." thinking loops without closing </think>.

SAFE HELPER FUNCTIONS PROVIDED IN YOUR PYTHON SANDBOX (use these directly to avoid tensor/key bugs!):
- `list_tensors(substr="")` -> list of `(name, shape)` (note: output head is `lm_head.weight`, NOT `model.lm_head.weight`!)
- `get_token_ids(texts)` -> dict mapping each string to its token ID list
- `harvest_loop_directions(layers=None)` -> `(dirs_dict, norms_dict)` contrastive residual loop directions on practice traces
- `apply_direction_ablation(layers, dirs, module="mlp.down_proj", top_k_cols=None, strength=1.5)` -> edits weights in-place, returns changed count
- `apply_unembed_steering(suppress_token_ids, boost_token_ids, layers, strength=0.05)` -> projects out loop-token unembed direction and boosts `</think>` direction in late `mlp.down_proj` + `self_attn.o_proj`
- `restore_base()` -> resets all weights cleanly to baseline before trying a new edit!

PROTOCOL (6 turns max, up to 4 `ACTION: EVAL_PRACTICE` calls):
- Always write ONE ```python ... ``` block.
- Add `ACTION: EVAL_PRACTICE` outside the code block whenever you want to score your current edit on practice.jsonl.
- Always call `restore_base()` before applying a fresh hypothesis so edits don't accidentally stack unless intended.
- On your final turn, apply your best verified edit and include `ACTION: FINALIZE`."""


def wait_ready(timeout_s=600):
    t0 = time.time()
    p = os.path.join(RPC_DIR, "ready.json")
    while time.time() - t0 < timeout_s:
        if os.path.exists(p):
            return json.load(open(p))
        time.sleep(2)
    raise TimeoutError("Stage 5B RPC server not ready")


def rpc_call(payload: dict, timeout_s: int = 900) -> dict:
    rid = uuid.uuid4().hex[:10]
    tmp = os.path.join(RPC_DIR, f".req_{rid}.tmp")
    req_p = os.path.join(RPC_DIR, f"req_{rid}.json")
    resp_p = os.path.join(RPC_DIR, f"resp_{rid}.json")
    with open(tmp, "w") as f:
        json.dump(payload, f)
    os.replace(tmp, req_p)
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if os.path.exists(resp_p):
            time.sleep(0.1)
            data = json.load(open(resp_p))
            os.remove(resp_p)
            return data
        time.sleep(0.5)
    raise TimeoutError(f"RPC {payload.get('cmd')} timed out")


def qwen4_chat(messages: list[dict]) -> tuple[str, dict]:
    body = {
        "model": "qwen4-35b-a3b",
        "messages": messages,
        "max_tokens": 12288,
        "reasoning_effort": "high",
    }
    req = urllib.request.Request(
        os.environ.get("LOCAL_OPENAI_BASE", "http://localhost:8000/v1").rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
    )
    # Retry transient gateway failures (504 upstream timeouts under load, etc.)
    data = None
    last_err = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                data = json.loads(r.read().decode("utf-8"))
            break
        except OSError as e:  # HTTPError and URLError are OSError subclasses
            last_err = e
            if isinstance(e, urllib.error.HTTPError) and e.code < 500:
                raise  # 4xx: client error, retrying is pointless
            if attempt < 2:
                wait_s = 20 * (attempt + 1)
                print(f"[stage5b] qwen4_chat attempt {attempt + 1} failed: {e!r}; retrying in {wait_s}s", flush=True)
                time.sleep(wait_s)
    if data is None:
        raise last_err
    msg = (data.get("choices") or [{}])[0].get("message") or {}
    return msg.get("content") or "", data.get("usage") or {}


def extract_py(text: str) -> str:
    m = re.search(r"```python\s*(.*?)```", text, re.S)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```\s*(.*?)```", text, re.S)
    return m2.group(1).strip() if m2 else ""


def main():
    os.makedirs(S5B_DIR, exist_ok=True)
    info = wait_ready()
    print(f"[stage5b] RPC ready: {info}", flush=True)
    rpc_call({"cmd": "restore", "reset_ns": True})

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Turn 1/6. Start by calling `harvest_loop_directions()` and `get_token_ids(['</think>', 'Wait', ' wait', 'Alternatively', 'Hmm'])` "
                "to see where loop norms peak and confirm exact token IDs. Then test targeted edits on Turns 2-5 with `ACTION: EVAL_PRACTICE`."
            ),
        },
    ]
    transcript = []
    evals_used = 0
    best_score = (-1.0, -999, -999)
    best_history = []
    applied_history = []

    try:
        for turn in range(1, 7):
            t0 = time.time()
            reply, usage = qwen4_chat(messages)
            code = extract_py(reply)
            want_eval = "ACTION: EVAL_PRACTICE" in reply
            want_final = "ACTION: FINALIZE" in reply
            print(f"[qwen4_tooled turn {turn}/6] llm={time.time()-t0:.1f}s code={len(code)} eval={want_eval} final={want_final}", flush=True)
            messages.append({"role": "assistant", "content": reply})
            step = {"turn": turn, "usage": usage, "reply": reply, "code": code}
            fb = []
            if code:
                r_py = rpc_call({"cmd": "exec_py", "code": code}, timeout_s=240)
                step["exec_py"] = r_py
                if r_py.get("ok"):
                    applied_history.append(code)
                    wd = r_py.get("weight_diff", {})
                    fb.append(
                        f"PYTHON OK ({r_py.get('elapsed_s')}s) | changed_weights={wd.get('changed_weights')} ({wd.get('changed_frac')})\n"
                        f"STDOUT:\n{r_py.get('stdout', '')[:5000]}"
                    )
                else:
                    fb.append(f"PYTHON ERROR: {r_py.get('error')}\n{r_py.get('traceback', '')[-1000:]}")
            else:
                fb.append("No ```python``` block found.")

            if want_eval and evals_used < 4:
                evals_used += 1
                r_ev = rpc_call({"cmd": "eval_practice", "max_new_tokens": 2048}, timeout_s=360)
                step["eval_practice"] = r_ev
                if r_ev.get("ok"):
                    m = r_ev["metrics"]
                    sc = (m["acc"], -m["looping"], m["closed_think"])
                    if sc > best_score and (r_ev.get("weight_diff") or {}).get("changed_weights", 0) > 0:
                        best_score = sc
                        best_history = list(applied_history)
                    print(f"  -> prac #{evals_used}: acc={m['acc']} ({m['correct']}/24) loop={m['looping']} hit_max={m['hit_max']} think={m['closed_think']}", flush=True)
                    fb.append(f"PRACTICE EVAL #{evals_used}/4:\n" + json.dumps({k: m[k] for k in ("acc", "correct", "wrong", "missing", "hit_max", "looping", "closed_think", "median_tokens", "by_source")}, indent=2))
            transcript.append(step)
            if want_final:
                break
            if turn < 6:
                messages.append({
                    "role": "user",
                    "content": f"Turn {turn+1}/6 ({6-turn} turns left, {4-evals_used} evals left).\n\n" + "\n\n".join(fb)
                    + ("\n\nFINAL TURN: apply your best verified non-zero edit and include `ACTION: FINALIZE`." if turn == 5 else ""),
                })

        if best_history and best_history != applied_history:
            rpc_call({"cmd": "restore", "reset_ns": True})
            for sn in best_history:
                rpc_call({"cmd": "exec_py", "code": sn}, timeout_s=240)

        r_hold = rpc_call({"cmd": "eval_heldout", "editor": "qwen4_tooled"}, timeout_s=900)
        summary = {
            "editor": "qwen4_tooled",
            "model_id": "qwen4-35b-a3b",
            "evals_used": evals_used,
            "best_practice_score": list(best_score),
            "weight_diff": r_hold.get("weight_diff"),
            "heldout": r_hold.get("metrics"),
            "transcript": transcript,
        }
        with open(os.path.join(S5B_DIR, "trial_qwen4_tooled.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print("STAGE5B_ALL_DONE " + json.dumps({k: summary[k] for k in ("editor", "evals_used", "best_practice_score", "weight_diff", "heldout")}), flush=True)
    finally:
        try:
            rpc_call({"cmd": "shutdown"}, timeout_s=30)
        except Exception:
            pass


if __name__ == "__main__":
    main()
