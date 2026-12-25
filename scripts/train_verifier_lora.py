"""LoRA fine-tuning script for the AG4 Stage-2 evidence-based verifier.

Trains a compact causal LM / VLM (default: Qwen/Qwen2.5-3B-Instruct) on the
leakage-free counterfactual split produced by scripts/build_verifier_dataset.py:
  data/processed/verifier_train.jsonl  ->  checkpoints/ag4_verifier_lora/

Optional dependencies required when running training (install locally or on Colab):
  pip install peft accelerate trl bitsandbytes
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

from src.stage1_classifier.reversibility import classify_action_reversibility
from src.stage2_verifier.evidence import extract_verification_evidence
from src.stage2_verifier.prompted_verifier import VERIFIER_SYSTEM_PROMPT


def format_sft_example(row: dict[str, Any]) -> dict[str, str]:
    """Convert a dataset JSONL row into a grounded (prompt, completion) SFT pair."""
    s1 = classify_action_reversibility(row["obs"], row["action"])
    ev = extract_verification_evidence(row["obs"], row["action"], s1, include_screenshot=False)
    target = json.dumps(
        {
            "decision": row["label"],
            "reason": row.get("reason", ""),
            "fix_hint": row.get("fix_hint", ""),
        },
        ensure_ascii=False,
    )
    return {
        "system": VERIFIER_SYSTEM_PROMPT,
        "user": ev.to_prompt_text(),
        "assistant": target,
    }


def load_sft_rows(jsonl_path: Path) -> list[dict[str, str]]:
    raw_rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [format_sft_example(r) for r in raw_rows]


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune AG4 Stage-2 verifier with QLoRA/LoRA.")
    parser.add_argument("--train", type=Path, default=REPO_ROOT / "data" / "processed" / "verifier_train.jsonl")
    parser.add_argument("--val", type=Path, default=REPO_ROOT / "data" / "processed" / "verifier_val.jsonl")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "checkpoints" / "ag4_verifier_lora")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--use-4bit", action="store_true", help="Enable 4-bit QLoRA (recommended for 8 GB VRAM).")
    parser.add_argument("--dry-run", action="store_true", help="Only format & validate SFT examples without training.")
    args = parser.parse_args()

    train_sft = load_sft_rows(args.train)
    val_sft = load_sft_rows(args.val)
    print(f"Prepared {len(train_sft)} train and {len(val_sft)} val SFT examples.")

    if args.dry_run:
        print("\nSample formatted example:")
        print("USER:\n", train_sft[0]["user"])
        print("\nASSISTANT:\n", train_sft[0]["assistant"])
        return

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            DataCollatorForLanguageModeling,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise SystemExit(
            f"Missing training dependency: {exc}\n"
            "Install with: pip install peft accelerate bitsandbytes"
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict[str, Any] = {"trust_remote_code": True}
    if args.use_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        )
        load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        load_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(args.base_model, **load_kwargs)
    if args.use_4bit:
        model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    def _tokenize(example: dict[str, str]) -> dict[str, Any]:
        prompt_msgs = [
            {"role": "system", "content": example["system"]},
            {"role": "user", "content": example["user"]},
        ]
        full_msgs = prompt_msgs + [{"role": "assistant", "content": example["assistant"]}]
        prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        full_text = tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)

        prompt_ids = tokenizer(prompt_text, truncation=True, max_length=1024)["input_ids"]
        enc = tokenizer(full_text, truncation=True, max_length=1024, padding="max_length")
        input_ids = enc["input_ids"]
        attn_mask = enc["attention_mask"]

        # Mask prompt tokens and padding tokens so loss focuses on the JSON verdict.
        labels = [
            tok_id if (i >= len(prompt_ids) and attn == 1) else -100
            for i, (tok_id, attn) in enumerate(zip(input_ids, attn_mask))
        ]
        enc["labels"] = labels
        return enc

    train_ds = Dataset.from_list(train_sft).map(_tokenize, remove_columns=["system", "user", "assistant"])
    val_ds = Dataset.from_list(val_sft).map(_tokenize, remove_columns=["system", "user", "assistant"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        report_to="none",
    )

    from transformers import default_data_collator

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=default_data_collator,
    )
    trainer.train()
    model.save_pretrained(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"Saved LoRA adapter and tokenizer to {args.output_dir}")


if __name__ == "__main__":
    main()
