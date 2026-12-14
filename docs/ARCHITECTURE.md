# Architecture — lora-forge

lora_forge/lora.py (LoRALinear r/alpha/dropout, merge/unmerge, inject_lora, adapter save/load), lora_forge/model.py (tiny char-GPT), lora_forge/data.py (corpus + JSONL dataset), lora_forge/train.py (pretrain + LoRA finetune loops), lora_forge/evaluate.py (base-vs-tuned val loss, generation compare), lora_forge/cli.py (demo/train CLI).

Entry points: `lora-forge demo` (installed), `python -m lora_forge demo`, `python main.py demo` (shim).
