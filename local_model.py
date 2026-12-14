"""
Single model-loading module. Nothing else in the repo loads model weights.

The model is a TransformerLens TransformerBridge (TransformerLens >= 4.0, where
HookedTransformer was removed). The bridge wraps the Hugging Face model and runs
HF's own forward pass, so activations are numerically HF's. enable_compatibility_mode()
is deliberately NOT called: it folds RMSNorm gains and centers weights, which is for
logit-lens / direct-logit-attribution work, not for probing the raw residual stream.

Configured by environment variables (set them before importing):
  * LINEAR_PROBE_MODEL    : HF model id (default meta-llama/Llama-3.2-3B-Instruct)
  * LINEAR_PROBE_QUANTIZE : "" | "int8" | "int4" (quanto, applied to the wrapped HF
                            model; default "" = fp16). Untested under the bridge.

Residual-stream convention (TransformerLens hook names):
  * index 0      : blocks.0.hook_resid_pre   = token embedding, input to block 0
  * index l (1..L): blocks.{l-1}.hook_resid_post = output of block l-1
                    (= blocks.{l}.hook_resid_pre). No final RMSNorm is applied.
"""
import os
import re

import torch
from transformer_lens import TransformerBridge

MODEL_ID  = os.environ.get("LINEAR_PROBE_MODEL",    "meta-llama/Llama-3.2-3B-Instruct")
_QUANTIZE = os.environ.get("LINEAR_PROBE_QUANTIZE", "").lower()

_device = ("mps" if torch.backends.mps.is_available()
           else "cuda" if torch.cuda.is_available() else "cpu")

model = TransformerBridge.boot_transformers(MODEL_ID, device=_device, dtype=torch.float16)
if _QUANTIZE in ("int8", "int4"):
    from optimum.quanto import quantize, freeze, qint8, qint4
    quantize(model.original_model, weights=qint8 if _QUANTIZE == "int8" else qint4)
    freeze(model.original_model)
model.eval()

tokenizer = model.tokenizer
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id
# Right padding so the last real token sits at index (len - 1) for every row; under a
# causal mask real tokens never attend to the pads after them.
tokenizer.padding_side = "right"

n_layers = model.cfg.n_layers
d_model  = model.cfg.d_model

RESID_HOOKS = (["blocks.0.hook_resid_pre"]
               + [f"blocks.{l}.hook_resid_post" for l in range(n_layers)])   # index 0..L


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
    Raw text in (BOS prepended by the tokenizer, no chat template), residual stream
    at the last real token out.

    Returns float16 tensor of shape (B, n_layers + 1, d_model) on CPU.
    """
    enc = tokenizer(texts, return_tensors="pt", padding=True).to(_device)
    _, cache = model.run_with_cache(enc["input_ids"], attention_mask=enc["attention_mask"],
                                    names_filter=RESID_HOOKS)
    last = enc["attention_mask"].sum(dim=1) - 1                  # (B,)
    rows = torch.arange(len(texts), device=_device)
    out = torch.stack([cache[name][rows, last] for name in RESID_HOOKS], dim=1)
    return out.to(torch.float16).cpu()
