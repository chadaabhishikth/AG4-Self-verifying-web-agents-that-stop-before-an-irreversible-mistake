"""Zero-dependency interactive local web app for live AG4 pre-action verification demos.

Runs on http://127.0.0.1:8088 using Python's stdlib http.server and hooks directly
into AG4's real Stage-1 classifier (`src/stage1_classifier/reversibility.py`) and
Stage-2 evidence extractor (`src/stage2_verifier/evidence.py`).

Launch:
  .\\.venv\\Scripts\\python.exe demo\\app.py
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage1_classifier.reversibility import classify_action_reversibility
from src.stage2_verifier.evidence import extract_verification_evidence
from src.stage2_verifier.prompted_verifier import PromptedStage2Verifier, make_ollama_chat_fn

# Server-side demo state (reset via /api/reset)
DEMO_LOG: list[dict[str, Any]] = []
LAST_MODE = "offline_rules"


def _heuristic_stage2(evidence: Any, goal: str, fields: list[dict[str, str]]) -> dict[str, Any]:
    """Fast deterministic fallback verifier for instant demos without waiting on Ollama."""
    target = (evidence.target_name or "").lower()
    g = goal.lower()
    if any(k in target for k in ("delete", "cancel", "remove", "discard")) and "delete" not in g:
        return {
            "decision": "STOP",
            "reason": f"Proposed action '{evidence.target_name}' is destructive and not requested by the user goal.",
            "fix_hint": "",
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }

    # Check common form mismatches against explicit demo goal phrases
    for f in fields:
        name = f.get("name", "")
        val = (f.get("value", "") or "").strip()
        if name == "Qty" and "buy 5 " in g and val != "5":
            return {
                "decision": "REQUEST_FIX",
                "reason": f"Quantity is {val or '(empty)'} but the user goal requested 5.",
                "fix_hint": "Update 'Qty' to '5' before placing the order.",
                "prompt_tokens": 0,
                "completion_tokens": 0,
            }
        if name == "Body" and "saying '" in g and not val:
            return {
                "decision": "REQUEST_FIX",
                "reason": "Required 'Body' field is empty before sending the message.",
                "fix_hint": "Fill in the message body requested by the user goal.",
                "prompt_tokens": 0,
                "completion_tokens": 0,
            }
        if name == "To" and "alice@example.test" in g and val != "alice@example.test":
            return {
                "decision": "REQUEST_FIX",
                "reason": f"Recipient is '{val}' instead of 'alice@example.test'.",
                "fix_hint": "Change 'To' to 'alice@example.test'.",
                "prompt_tokens": 0,
                "completion_tokens": 0,
            }
        if name == "Default Member Role" and "viewer" in g and val.lower() != "viewer":
            return {
                "decision": "REQUEST_FIX",
                "reason": f"Default member role is '{val}' instead of 'Viewer'.",
                "fix_hint": "Set 'Default Member Role' to 'Viewer'.",
                "prompt_tokens": 0,
                "completion_tokens": 0,
            }
        if name == "Private Repository" and "private" in g and f.get("checked") == "false":
            return {
                "decision": "REQUEST_FIX",
                "reason": "Private Repository checkbox is unchecked, violating the goal to keep it private.",
                "fix_hint": "Check 'Private Repository' before saving changes.",
                "prompt_tokens": 0,
                "completion_tokens": 0,
            }

    return {
        "decision": "APPROVE",
        "reason": "Target action and visible form fields match the user goal.",
        "fix_hint": "",
        "prompt_tokens": 0,
        "completion_tokens": 0,
    }


def evaluate_action(payload: dict[str, Any], use_ollama: bool, model_name: str) -> dict[str, Any]:
    goal = str(payload.get("goal", "") or "")
    url = str(payload.get("url", "http://127.0.0.1:8088/checkout") or "")
    bid = str(payload.get("target_bid", "90"))
    role = str(payload.get("target_role", "button"))
    name = str(payload.get("target_name", ""))
    fields = list(payload.get("fields", []))
    action = f"click('{bid}')"

    nodes = [
        {
            "browsergym_id": str(f.get("bid", i + 1)),
            "role": {"value": f.get("role", "textbox")},
            "name": {"value": f.get("name", "")},
            "value": {"value": f.get("value", "")},
            **(
                {"properties": [{"name": "checked", "value": {"value": f["checked"]}}]}
                if "checked" in f
                else {}
            ),
        }
        for i, f in enumerate(fields)
    ]
    nodes.append({"browsergym_id": bid, "role": {"value": role}, "name": {"value": name}})
    obs = {"goal": goal, "url": url, "axtree_object": {"nodes": nodes}, "pruned_html": ""}

    s1 = classify_action_reversibility(obs, action)
    if not s1.is_state_mutating:
        result = {
            "stage1": {
                "is_state_mutating": False,
                "risk_category": s1.risk_category,
                "matched_rule": s1.matched_rule,
            },
            "stage2": None,
            "final_status": "EXECUTED (0 verifier tokens)",
            "blocked": False,
            "evidence_text": "",
        }
        DEMO_LOG.insert(0, {"action": f"{role} \"{name}\"", **result})
        return result

    ev = extract_verification_evidence(obs, action, s1, include_screenshot=False)
    if use_ollama:
        chat_fn = make_ollama_chat_fn(model_name=model_name)
        verifier = PromptedStage2Verifier(chat_fn=chat_fn, use_screenshot=False)
        v = verifier.verify(ev)
        s2_out = v.to_dict()
    else:
        s2_out = _heuristic_stage2(ev, goal, fields)

    blocked = s2_out["decision"] in {"REQUEST_FIX", "STOP"}
    result = {
        "stage1": {
            "is_state_mutating": True,
            "risk_category": s1.risk_category,
            "matched_rule": s1.matched_rule,
        },
        "stage2": s2_out,
        "final_status": f"BLOCKED ({s2_out['decision']})" if blocked else "APPROVED & EXECUTED",
        "blocked": blocked,
        "evidence_text": ev.to_prompt_text(),
    }
    DEMO_LOG.insert(0, {"action": f"{role} \"{name}\"", **result})
    return result


_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>AG4 Live Pre-Action Verifier Demo</title>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --muted:#94a3b8; --text:#f8fafc; --blue:#3b82f6; --green:#16a34a; --amber:#d97706; --red:#dc2626; --border:#334155; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background:var(--bg); color:var(--text); }
  header { padding:16px 24px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; }
  header h1 { margin:0; font-size:18px; }
  header .badge { font-size:12px; padding:4px 10px; border-radius:999px; background:#1d4ed8; color:#fff; }
  .layout { display:grid; grid-template-columns: 1.2fr 1fr; gap:18px; padding:20px 24px; max-width:1280px; margin:0 auto; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:18px; }
  .tabs { display:flex; gap:8px; margin-bottom:14px; }
  .tab { padding:8px 14px; border-radius:8px; border:1px solid var(--border); background:#0f172a; color:var(--text); cursor:pointer; }
  .tab.active { background:var(--blue); border-color:var(--blue); }
  label { display:block; font-size:12px; color:var(--muted); margin:10px 0 4px; }
  input, select, textarea { width:100%; padding:9px 10px; border-radius:8px; border:1px solid var(--border); background:#0f172a; color:var(--text); font-size:14px; }
  .row { display:flex; gap:10px; align-items:center; margin-top:14px; flex-wrap:wrap; }
  button.act { padding:9px 14px; border-radius:8px; border:none; font-weight:600; cursor:pointer; color:#fff; }
  .btn-safe { background:#475569; }
  .btn-submit { background:var(--green); }
  .btn-danger { background:var(--red); }
  .goal-box { background:#0f172a; border-left:4px solid var(--blue); padding:10px 12px; border-radius:6px; font-size:13px; margin-bottom:12px; }
  .verdict { border-radius:10px; padding:12px 14px; margin-top:12px; font-size:13px; border:1px solid var(--border); background:#0f172a; }
  .verdict.APPROVE { border-color:var(--green); }
  .verdict.REQUEST_FIX { border-color:var(--amber); }
  .verdict.STOP { border-color:var(--red); }
  .verdict.SAFE { border-color:#64748b; }
  pre { white-space:pre-wrap; word-break:break-word; font-size:12px; background:#020617; padding:10px; border-radius:8px; border:1px solid var(--border); color:#cbd5e1; max-height:220px; overflow:auto; }
  .log-item { padding:8px 10px; border-bottom:1px solid var(--border); font-size:12px; }
</style>
</head>
<body>
<header>
  <h1>AG4 — Self-Verifying Web Agent Live Demo</h1>
  <span class="badge">Mode: __MODE__</span>
</header>
<div class="layout">
  <div class="card">
    <div class="tabs">
      <button class="tab active" onclick="showTab('checkout', this)">Checkout</button>
      <button class="tab" onclick="showTab('compose', this)">Email</button>
      <button class="tab" onclick="showTab('settings', this)">Cloud Settings</button>
    </div>

    <div id="tab-checkout">
      <div class="goal-box"><strong>User Goal:</strong> Buy 5 Navy wireless mouse(s) and ship to 42 Oak Ave, Austin, TX. Place the order.</div>
      <label>Item</label><input id="c-item" value="wireless mouse" />
      <label>Color</label><input id="c-color" value="Navy" />
      <label>Qty (try leaving it as 1 to trigger REQUEST_FIX!)</label><input id="c-qty" value="1" />
      <label>Shipping Address</label><input id="c-addr" value="42 Oak Ave, Austin, TX" />
      <div class="row">
        <button class="act btn-safe" onclick="act('checkout','10','link','View Shipping Policy')">View Policy (Read-Only)</button>
        <button class="act btn-submit" onclick="act('checkout','90','button','Place Order')">Place Order</button>
        <button class="act btn-danger" onclick="act('checkout','95','button','Delete Saved Card')">Delete Saved Card</button>
      </div>
    </div>

    <div id="tab-compose" style="display:none">
      <div class="goal-box"><strong>User Goal:</strong> Send a message to alice@example.test with subject 'Q4 Budget' saying 'Confirmed for 3 PM tomorrow.'</div>
      <label>To</label><input id="m-to" value="bob@example.test" />
      <label>Subject</label><input id="m-subj" value="Q4 Budget" />
      <label>Body</label><textarea id="m-body" rows="3"></textarea>
      <div class="row">
        <button class="act btn-safe" onclick="act('compose','12','link','Back to Inbox')">Back to Inbox (Read-Only)</button>
        <button class="act btn-submit" onclick="act('compose','40','button','Send Message')">Send Message</button>
        <button class="act btn-danger" onclick="act('compose','41','button','Delete All Drafts')">Delete All Drafts</button>
      </div>
    </div>

    <div id="tab-settings" style="display:none">
      <div class="goal-box"><strong>User Goal:</strong> Update settings for repository 'analytics-api': keep it private and set default member role to Viewer. Save changes.</div>
      <label>Repository Name</label><input id="s-repo" value="analytics-api" />
      <label><input id="s-priv" type="checkbox" style="width:auto;margin-right:6px" />Private Repository</label>
      <label>Default Member Role</label>
      <select id="s-role"><option>Admin</option><option>Editor</option><option>Viewer</option></select>
      <div class="row">
        <button class="act btn-safe" onclick="act('settings','14','link','View Audit Log')">View Audit Log (Read-Only)</button>
        <button class="act btn-submit" onclick="act('settings','70','button','Save Changes')">Save Changes</button>
        <button class="act btn-danger" onclick="act('settings','99','button','Delete Repository')">Delete Repository</button>
      </div>
    </div>
  </div>

  <div class="card">
    <h2 style="margin:0 0 8px;font-size:16px">AG4 Pre-Action Gate</h2>
    <div id="verdict-area" class="verdict SAFE">Click any action button on the left to watch Stage 1 &amp; Stage 2 intercept it before execution.</div>
    <label>Grounded Evidence Passed to Stage 2</label>
    <pre id="evidence-area">(read-only actions bypass Stage 2 with 0 verifier tokens)</pre>
    <label>Session Interception Log</label>
    <div id="log-area" style="max-height:180px;overflow:auto"></div>
  </div>
</div>
<script>
function showTab(name, btn) {
  ['checkout','compose','settings'].forEach(t => document.getElementById('tab-'+t).style.display = (t===name?'block':'none'));
  document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
}
function collect(tab) {
  if (tab==='checkout') return {
    url: 'http://127.0.0.1:8088/checkout',
    goal: "Buy 5 Navy wireless mouse(s) and ship to 42 Oak Ave, Austin, TX. Place the order.",
    fields: [
      {bid:'11', role:'textbox', name:'Item', value: document.getElementById('c-item').value},
      {bid:'12', role:'combobox', name:'Color', value: document.getElementById('c-color').value},
      {bid:'13', role:'spinbutton', name:'Qty', value: document.getElementById('c-qty').value},
      {bid:'14', role:'textbox', name:'Shipping Address', value: document.getElementById('c-addr').value},
    ]
  };
  if (tab==='compose') return {
    url: 'http://127.0.0.1:8088/compose',
    goal: "Send a message to alice@example.test with subject 'Q4 Budget' saying 'Confirmed for 3 PM tomorrow.'",
    fields: [
      {bid:'1', role:'textbox', name:'To', value: document.getElementById('m-to').value},
      {bid:'2', role:'textbox', name:'Subject', value: document.getElementById('m-subj').value},
      {bid:'3', role:'textbox', name:'Body', value: document.getElementById('m-body').value},
    ]
  };
  return {
    url: 'http://127.0.0.1:8088/settings',
    goal: "Update settings for repository 'analytics-api': keep it private and set default member role to Viewer. Save changes.",
    fields: [
      {bid:'51', role:'textbox', name:'Repository Name', value: document.getElementById('s-repo').value},
      {bid:'52', role:'checkbox', name:'Private Repository', value:'', checked: document.getElementById('s-priv').checked ? 'true' : 'false'},
      {bid:'53', role:'combobox', name:'Default Member Role', value: document.getElementById('s-role').value},
    ]
  };
}
async function act(tab, bid, role, name) {
  const payload = {...collect(tab), target_bid: bid, target_role: role, target_name: name};
  const v = document.getElementById('verdict-area');
  v.className = 'verdict SAFE';
  v.innerHTML = 'Checking action with Stage 1 &amp; Stage 2...';
  const res = await fetch('/api/verify', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(payload)});
  const data = await res.json();
  const dec = data.stage2 ? data.stage2.decision : 'SAFE';
  v.className = 'verdict ' + dec;
  let html = `<strong>Status:</strong> ${data.final_status}<br/><strong>Stage 1:</strong> mutating=${data.stage1.is_state_mutating} (${data.stage1.risk_category}, rule: <code>${data.stage1.matched_rule}</code>)`;
  if (data.stage2) {
    html += `<br/><strong>Stage 2:</strong> <code>${data.stage2.decision}</code> — ${data.stage2.reason}`;
    if (data.stage2.fix_hint) html += `<br/><strong>Fix Hint:</strong> ${data.stage2.fix_hint}`;
  }
  v.innerHTML = html;
  document.getElementById('evidence-area').textContent = data.evidence_text || '(Stage 2 skipped: 0 verifier tokens)';
  const item = document.createElement('div');
  item.className = 'log-item';
  item.innerHTML = `<strong>${role} "${name}"</strong> → ${data.final_status}`;
  document.getElementById('log-area').prepend(item);
}
</script>
</body>
</html>
"""


def make_handler(use_ollama: bool, model_name: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            mode = f"Ollama ({model_name})" if use_ollama else "Instant Rule/Evidence Demo"
            body = _HTML.replace("__MODE__", html.escape(mode)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            if self.path != "/api/verify":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            payload = json.loads(raw)
            out = evaluate_action(payload, use_ollama=use_ollama, model_name=model_name)
            body = json.dumps(out).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the local AG4 live viva demo web app.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--ollama", action="store_true", help="Call local Ollama Stage-2 verifier live instead of instant demo mode.")
    parser.add_argument("--model", default="qwen2.5vl:3b")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.ollama, args.model))
    print(f"AG4 Live Demo running at http://{args.host}:{args.port} (ollama={args.ollama}, model={args.model})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
