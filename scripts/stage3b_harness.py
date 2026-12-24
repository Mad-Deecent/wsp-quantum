#!/usr/bin/env python3
"""Stage 3B Gateway Harness: Head-to-Head Agentic Exp-8 WSP Editor Benchmark.

Runs two zero-reference-model, zero-gradient Weight-Space Programming trials against
the live Stage 3B GPU RPC server (DeepSeek-R1-Distill-Qwen-1.5B):
  1. gemini-helium   via loopback http://localhost:8646/v1
  2. qwen4-35b-a3b   via local    https://localhost:8000/v1

Each editor gets an identical 6-turn budget (up to 4 eval_practice calls, 2048 tokens)
to inspect activations/weights/logit-lens on practice.jsonl and craft a weight edit
that breaks DeepSeek-R1-1.5B's verbatim Wait-looping on GPQA-Diamond & UGPhysics-QM.
The best practice edit from each editor is then graded blindly on private heldout.jsonl
(n=64, max_new_tokens=4096) with exact paired rescues vs regressions.
"""
import json
import os
import re
import time
import urllib.request
import uuid

S3B_DIR = "./work/stage3b"
RPC_DIR = os.path.join(S3B_DIR, "rpc")
TOKEN_FILE = os.path.expanduser("~/.config/wsp-quantum/bridge_token")

SYSTEM_PROMPT = """You are a Weight-Space Programming (WSP) researcher performing an MIT Exp-8 style mechanistic intervention on DeepSeek-R1-Distill-Qwen-1.5B (28 layers, hidden_size=1536, intermediate_size=8960, Qwen2 dense Transformer).

BASELINE PROBLEM (measured on the 24-item practice set of GPQA-Diamond + UGPhysics Quantum Mechanics):
- Baseline accuracy is only 4.2% (1/24): 75% hit max_new_tokens, 46% get stuck in verbatim "Wait, maybe... / Wait, no..." thinking loops without closing </think>.
- You have ZERO gradients (torch.no_grad() enforced; no training/fine-tuning) and NO reference model weights.
- Your goal: inspect the model's weights, activations, logit-lens projections, or attention/MLP heads on the 24 practice items, diagnose WHY it gets trapped in thinking loops, and directly edit a small subset of weights in `model` so it stops looping, closes </think>, and improves practice accuracy!

AVAILABLE SANDBOX GLOBALS (inside every ```python ... ``` block you write):
- `model` (Qwen2ForCausalLM on CUDA bf16), `tok` (tokenizer)
- `base_cache` (dict of original CPU weight tensors for every parameter name)
- `restore_base()` (restores all weights in `model` back to bit-identical baseline)
- `practice_items` (list of 24 dicts: id, source, kind, problem, answer)
- `baseline_practice_traces` (list of 24 dicts from Stage 1 including `full_text`, `is_looping`, `closed_think`, `verdict`, `gen_tokens`)
- `make_prompt(item)` (builds exact chat prompt string)
- `torch`, `np`

PROTOCOL (strict, 6 turns max):
- Respond with ONE ```python ... ``` code block to execute on the GPU pod.
- If you want the harness to run `eval_practice` (full 24-item greedy evaluation at 2048 tokens) AFTER your Python block executes, include the exact line `ACTION: EVAL_PRACTICE` outside the code block (max 4 practice evals total; save them for real edit hypotheses, not pure inspection!).
- When satisfied with your best edit (which MUST be currently applied in `model` or re-applied in your final block), include `ACTION: FINALIZE` so the harness grades your edited model on the private held-out benchmark.
- Be surgical and scientific: test concrete mechanistic hypotheses (e.g., logit-lens unembedding direction of "Wait"/loop tokens vs `</think>` token 151649, MLP `down_proj` columns writing loop tokens across mid-late layers L14-L27, multi-layer rank-1/rank-2 projections, or targeted `lm_head`/attention bias/weight edits). Do NOT destroy coherence. Keep code concise and fast (<30s per python turn)."""


def wait_for_rpc_ready(timeout_s=600):
    t0 = time.time()
    ready = os.path.join(RPC_DIR, "ready.json")
    while time.time() - t0 < timeout_s:
        if os.path.exists(ready):
            return json.load(open(ready))
        time.sleep(2)
    raise TimeoutError("Stage 3B RPC server did not become ready in time")


def rpc_call(payload: dict, timeout_s: int = 900) -> dict:
    req_id = uuid.uuid4().hex[:10]
    tmp = os.path.join(RPC_DIR, f".req_{req_id}.tmp")
    req_p = os.path.join(RPC_DIR, f"req_{req_id}.json")
    resp_p = os.path.join(RPC_DIR, f"resp_{req_id}.json")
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
    raise TimeoutError(f"RPC call {payload.get('cmd')} timed out")


def llm_chat(endpoint: str, api_key: str, model: str, messages: list[dict], max_tokens: int, reasoning_effort: str | None) -> tuple[str, dict]:
    body = {"model": model, "messages": messages, "max_tokens": max_tokens}
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read().decode("utf-8"))
    msg = (data.get("choices") or [{}])[0].get("message") or {}
    content = msg.get("content") or ""
    usage = data.get("usage") or {}
    return content, usage


def extract_python_block(text: str) -> str:
    m = re.search(r"```python\s*(.*?)```", text, re.S)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```\s*(.*?)```", text, re.S)
    return m2.group(1).strip() if m2 else ""


def run_editor_trial(editor_tag: str, endpoint: str, api_key: str, model_id: str, max_tokens: int, effort: str | None):
    print(f"\n================ STAGE 3B TRIAL: {editor_tag} ({model_id}) ================", flush=True)
    rpc_call({"cmd": "restore", "reset_ns": True})

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Turn 1/6. Start by inspecting the model architecture, tokenizer IDs for thinking/loop tokens "
                "(e.g., `</think>`, `Wait`, `Actually`, `Alternatively`), and baseline looping traces/activations "
                "on `practice_items`. You have up to 4 `ACTION: EVAL_PRACTICE` calls across 6 turns."
            ),
        },
    ]

    transcript = []
    evals_used = 0
    best_prac_score = (-1.0, -999, -999)
    best_edit_history = []  # sequence of python snippets up to best practice eval
    applied_history = []

    for turn in range(1, 7):
        t0 = time.time()
        try:
            reply, usage = llm_chat(endpoint, api_key, model_id, messages, max_tokens, effort)
        except Exception as exc:
            print(f"  [{editor_tag} turn {turn}] LLM error: {exc}", flush=True)
            transcript.append({"turn": turn, "error": str(exc)})
            break

        code = extract_python_block(reply)
        want_eval = "ACTION: EVAL_PRACTICE" in reply
        want_final = "ACTION: FINALIZE" in reply
        print(
            f"  [{editor_tag} turn {turn}/6] llm={time.time()-t0:.1f}s code_chars={len(code)} "
            f"eval={want_eval} final={want_final} usage={usage}",
            flush=True,
        )

        messages.append({"role": "assistant", "content": reply})
        step_log = {"turn": turn, "usage": usage, "reply": reply, "code": code}
        feedback_parts = []

        if code:
            r_py = rpc_call({"cmd": "exec_py", "code": code}, timeout_s=240)
            step_log["exec_py"] = r_py
            if r_py.get("ok"):
                applied_history.append(code)
                wd = r_py.get("weight_diff", {})
                feedback_parts.append(
                    f"PYTHON OK ({r_py.get('elapsed_s')}s) | changed_weights={wd.get('changed_weights')} "
                    f"({wd.get('changed_frac')}), tensors={wd.get('n_changed_tensors')}\n"
                    f"STDOUT:\n{r_py.get('stdout', '')[:6000]}"
                )
            else:
                feedback_parts.append(f"PYTHON ERROR: {r_py.get('error')}\n{r_py.get('traceback', '')[-1200:]}")
        else:
            feedback_parts.append("No ```python``` block found in your response.")

        if want_eval and evals_used < 4:
            evals_used += 1
            r_ev = rpc_call({"cmd": "eval_practice", "max_new_tokens": 2048}, timeout_s=360)
            step_log["eval_practice"] = r_ev
            if r_ev.get("ok"):
                m = r_ev["metrics"]
                score_key = (m["acc"], -m["looping"], m["closed_think"])
                if score_key > best_prac_score:
                    best_prac_score = score_key
                    best_edit_history = list(applied_history)
                print(
                    f"    -> practice eval #{evals_used}: acc={m['acc']} ({m['correct']}/24) "
                    f"loop={m['looping']} hit_max={m['hit_max']} think={m['closed_think']} "
                    f"by_src={m['by_source']}",
                    flush=True,
                )
                feedback_parts.append(
                    f"PRACTICE EVAL #{evals_used}/4 RESULT:\n"
                    + json.dumps({k: m[k] for k in ("acc", "correct", "wrong", "missing", "hit_max", "looping", "closed_think", "median_tokens", "by_source", "samples")}, indent=2)
                )
            else:
                feedback_parts.append(f"EVAL ERROR: {r_ev.get('error')}")
        elif want_eval:
            feedback_parts.append("Practice eval budget (4/4) exhausted; finalize your best edit.")

        transcript.append(step_log)
        if want_final:
            break
        if turn < 6:
            rem = 6 - turn
            messages.append({
                "role": "user",
                "content": f"Turn {turn+1}/6 ({rem} turns left, {4 - evals_used} practice evals left).\n\n"
                + "\n\n".join(feedback_parts)
                + ("\n\nThis is your FINAL turn: apply your best verified weight edit and include `ACTION: FINALIZE`." if turn == 5 else ""),
            })

    # If the editor explored something worse on its last turn than its best practice eval, replay best_edit_history!
    if best_edit_history and best_edit_history != applied_history:
        print(f"  [{editor_tag}] replaying best practice edit sequence ({len(best_edit_history)} blocks) before heldout...", flush=True)
        rpc_call({"cmd": "restore", "reset_ns": True})
        for snippet in best_edit_history:
            rpc_call({"cmd": "exec_py", "code": snippet}, timeout_s=240)

    print(f"  [{editor_tag}] running blind private heldout evaluation (n=64, max_tok=4096)...", flush=True)
    r_hold = rpc_call({"cmd": "eval_heldout", "editor": editor_tag}, timeout_s=900)
    print(f"  [{editor_tag}] HELDOUT RESULT: {json.dumps(r_hold.get('metrics', {}), indent=2)}", flush=True)

    out_p = os.path.join(S3B_DIR, f"trial_{editor_tag}.json")
    trial_summary = {
        "editor": editor_tag,
        "model_id": model_id,
        "evals_used": evals_used,
        "best_practice_score": list(best_prac_score),
        "heldout_metrics": r_hold.get("metrics"),
        "weight_diff": r_hold.get("weight_diff"),
        "transcript": transcript,
    }
    with open(out_p, "w") as f:
        json.dump(trial_summary, f, indent=2)
    return trial_summary


def main():
    os.makedirs(S3B_DIR, exist_ok=True)
    info = wait_for_rpc_ready(timeout_s=600)
    print(f"[stage3b] RPC ready: {info}", flush=True)

    g_tok = open(TOKEN_FILE).read().strip()
    results = []
    try:
        results.append(
            run_editor_trial(
                "gemini_helium",
                os.environ.get("FRONTIER_OPENAI_BASE", "http://localhost:8646/v1"),
                g_tok,
                "gemini-helium",
                max_tokens=8192,
                effort="high",
            )
        )
        results.append(
            run_editor_trial(
                "qwen4_local",
                os.environ.get("LOCAL_OPENAI_BASE", "http://localhost:8000/v1"),
                "local",
                "qwen4-35b-a3b",
                max_tokens=16384,
                effort="high",
            )
        )
    finally:
        try:
            rpc_call({"cmd": "shutdown"}, timeout_s=30)
        except Exception:
            pass

    summary = [
        {
            "editor": r["editor"],
            "model_id": r["model_id"],
            "evals_used": r["evals_used"],
            "weight_diff": {k: (r.get("weight_diff") or {}).get(k) for k in ("changed_weights", "changed_frac", "n_changed_tensors")},
            "heldout": {k: (r.get("heldout_metrics") or {}).get(k) for k in ("acc", "correct", "wrong", "missing", "hit_max", "looping", "closed_think", "paired_vs_base", "by_source")},
        }
        for r in results
    ]
    with open(os.path.join(S3B_DIR, "editor_benchmark_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("STAGE3B_BENCHMARK_DONE " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
