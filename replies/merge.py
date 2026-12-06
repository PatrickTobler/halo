"""Merge a LoRA adapter into its base model on local disk, for jobs that cannot store the merged model.

    python merge.py BASE_MODEL ADAPTER_DIR OUTPUT_DIR
"""

import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

if __name__ == "__main__":
    base, adapter, output = sys.argv[1:4]
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16)
    PeftModel.from_pretrained(model, adapter).merge_and_unload().save_pretrained(output)
    AutoTokenizer.from_pretrained(base).save_pretrained(output)
