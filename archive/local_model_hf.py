"""
SUPERSEDED by the TransformerLens loader in ../local_model.py; kept for provenance.
Produced activations/sst2-*_acts_Llama-3B.npz under transformers 5.8.1.

Single model-loading module. Nothing else in the repo calls from_pretrained.

Configured by environment variables (set them before importing):
  * LINEAR_PROBE_MODEL    : HF model id (default meta-llama/Llama-3.2-3B-Instruct)
  * LINEAR_PROBE_QUANTIZE : "" | "int8" | "int4" (quanto; default "" = fp16)

Residual-stream convention, matching the task-vector project's hooks:
  * index 0      : output of embed_tokens (token embedding, before any block)
  * index l (1..L): output of decoder block l-1, i.e. the residual stream after
                    block l-1 has written into it. No final RMSNorm is applied,
                    unlike HF's output_hidden_states[-1].
"""
import os
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID  = os.environ.get("LINEAR_PROBE_MODEL",    "meta-llama/Llama-3.2-3B-Instruct")
_QUANTIZE = os.environ.get("LINEAR_PROBE_QUANTIZE", "").lower()

_device = ("mps" if torch.backends.mps.is_available()
           else "cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id
# Right padding so the last real token sits at index (len - 1) for every row.
tokenizer.padding_side = "right"

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, device_map={"": _device})
if _QUANTIZE in ("int8", "int4"):
    from optimum.quanto import quantize, freeze, qint8, qint4
    quantize(model, weights=qint8 if _QUANTIZE == "int8" else qint4)
    freeze(model)
model.eval()

n_layers = len(model.model.layers)
d_model  = model.config.hidden_size


def model_tag(model_id: str = MODEL_ID) -> str:
    """Canonical short tag used in every filename, e.g. 'Llama-3B'."""
    m = re.search(r"(\d+\.?\d*)[Bb]", model_id)
    size = f"{m.group(1)}B" if m else model_id.split("/")[-1]
    name = model_id.lower()
    for fam, tag in (("qwen", "Qwen"), ("llama", "Llama"),
                     ("mistral", "Mistral"), ("gemma", "Gemma")):
        if fam in name:
            base = "-Base" if "instruct" not in name and "-it" not in name else ""
            return f"{tag}-{size}{base}"
    return model_id.split("/")[-1]


@torch.no_grad()
def last_token_residuals(texts: list[str]) -> torch.Tensor:
    """
    Raw text in (no chat template), residual stream at the last real token out.

    Returns float16 tensor of shape (B, n_layers + 1, d_model) on CPU.
    """
    buf: dict[int, torch.Tensor] = {}
    handles = []

    def _mk(idx):
        def _hook(module, inp, out):
            buf[idx] = out[0] if isinstance(out, tuple) else out
        return _hook

    handles.append(model.model.embed_tokens.register_forward_hook(_mk(0)))
    for l, block in enumerate(model.model.layers):
        handles.append(block.register_forward_hook(_mk(l + 1)))
    try:
        enc = tokenizer(texts, return_tensors="pt", padding=True).to(_device)
        model(**enc, use_cache=False)
        last = enc["attention_mask"].sum(dim=1) - 1            # (B,)
        rows = torch.arange(len(texts), device=_device)
        out = torch.stack([buf[i][rows, last] for i in range(n_layers + 1)], dim=1)
    finally:
        for h in handles:
            h.remove()
    return out.to(torch.float16).cpu()
