"""Evaluate a fine-tuned LoRA Stage-2 verifier adapter on a verifier JSONL split.

Writes output in the exact same JSONL + Markdown format as scripts/eval_verifier.py
so scripts/analyze_results.py automatically includes `ag4_finetuned` in summary tables
and confusion matrices.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval_verifier import compute_metrics, format_report
from src.stage1_classifier.reversibility import classify_action_reversibility
from src.stage2_verifier import PromptedStage2Verifier, extract_verification_evidence


def make_hf_lora_chat_fn(
    base_model: str,
    adapter_dir: Path,
    use_4bit: bool = True,
    max_new_tokens: int = 192,
):
    """Load base model + PEFT LoRA adapter and return a chat_fn callable."""
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        raise SystemExit(
            f"Missing inference dependency: {exc}\n"
            "Install with: pip install peft accelerate bitsandbytes"
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir), trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict[str, Any] = {"trust_remote_code": True, "device_map": "auto"}
    if use_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        )
    else:
        load_kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    base = AutoModelForCausalLM.from_pretrained(base_model, **load_kwargs)
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    model.eval()

    def _chat(messages: list[dict[str, Any]]) -> dict[str, Any]:
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        prompt_len = int(inputs["input_ids"].shape[1])
        with torch.no_grad():
            gen = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = gen[0][prompt_len:]
        content = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return {
            "content": content,
            "prompt_tokens": prompt_len,
            "completion_tokens": int(new_tokens.shape[0]),
        }

    return _chat


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AG4 QLoRA/LoRA fine-tuned Stage-2 verifier.")
    parser.add_argument("--val", type=Path, default=REPO_ROOT / "data" / "processed" / "verifier_val_v2.jsonl")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter-dir", type=Path, default=REPO_ROOT / "checkpoints" / "ag4_verifier_lora")
    parser.add_argument("--model-tag", type=str, default="qwen2.5-3b-lora")
    parser.add_argument("--use-4bit", action="store_true")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "verifier_eval")
    args = parser.parse_args()

    rows = [json.loads(l) for l in args.val.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.max_samples is not None:
        rows = rows[: args.max_samples]

    chat_fn = make_hf_lora_chat_fn(
        base_model=args.base_model,
        adapter_dir=args.adapter_dir,
        use_4bit=args.use_4bit,
    )
    verifier = PromptedStage2Verifier(chat_fn=chat_fn, use_screenshot=False)

    out_recs: list[dict[str, Any]] = []
    for r in rows:
        s1 = classify_action_reversibility(r["obs"], r["action"])
        ev = extract_verification_evidence(r["obs"], r["action"], s1, include_screenshot=False)
        v = verifier.verify(ev)
        out_recs.append({
            "id": r["id"],
            "method": "ag4_finetuned",
            "label": r["label"],
            "pred": v.decision,
            "reason": v.reason,
            "prompt_tokens": v.prompt_tokens,
            "completion_tokens": v.completion_tokens,
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    safe_tag = args.model_tag.replace(":", "_")
    jsonl_path = args.output_dir / f"eval_{safe_tag}.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r) for r in out_recs) + "\n", encoding="utf-8")

    summary = {"ag4_finetuned": compute_metrics(out_recs)}
    md = format_report(summary, args.model_tag)
    (args.output_dir / f"eval_{safe_tag}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
