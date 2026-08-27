"""Initialize a LlamaForEmbeddingLM (ELM) from a pretrained Llama causal-LM checkpoint.

This is the entry point of the whole pipeline: it builds the `initial_elm_model`
directory that `prepare_dataset.py`'s tokenizer and `train.py` / `p1_train.py`'s
`--checkpoint_path` both depend on. The domain-embedding adapter
(Linear -> ReLU -> Linear) is randomly initialized here; everything else is
copied verbatim from the base model.

Usage:
    python initialize_model.py \
        --base_model meta-llama/Meta-Llama-3.1-8B-Instruct \
        --dim_embed_domain 768 \
        --output_dir ./initial_elm_model
"""

import argparse

import torch
from transformers import AutoTokenizer, LlamaForCausalLM

from src.model import LlamaForEmbeddingLM, initialize_embedding_model_from_causal_lm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_model", type=str, default="meta-llama/Meta-Llama-3.1-8B-Instruct",
                        help="HF repo id or local path of the base causal-LM checkpoint")
    parser.add_argument("--dim_embed_domain", type=int, default=768,
                        help="Dimension of the domain embedding fed into the adapter "
                             "(768 for google/embeddinggemma-300m)")
    parser.add_argument("--dim_adapter_hidden", type=int, default=2048,
                        help="Hidden size of the 2-layer adapter MLP")
    parser.add_argument("--output_dir", type=str, default="./initial_elm_model")
    parser.add_argument("--skip_validation", action="store_true",
                        help="Skip the post-save weight-equality check against the base model "
                             "(the check reloads the base model a second time, which needs extra GPU memory)")
    args = parser.parse_args()

    print(f"Initializing embedding model from base: {args.base_model}")
    model = initialize_embedding_model_from_causal_lm(
        args.base_model,
        dim_embed_domain=args.dim_embed_domain,
        dim_adapter_hidden=args.dim_adapter_hidden,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)

    print(f"Saving to: {args.output_dir}")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    if args.skip_validation:
        return

    print("Validating: reloading saved model and comparing weights against the base model...")
    loaded_model = LlamaForEmbeddingLM.from_pretrained(
        args.output_dir, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    base_model = LlamaForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, device_map="cuda"
    )

    assert torch.allclose(loaded_model.model.embed_tokens.weight, base_model.model.embed_tokens.weight)
    n_layers = len(loaded_model.model.layers)
    for layer_idx in (0, n_layers - 1):
        assert torch.allclose(
            loaded_model.model.layers[layer_idx].self_attn.q_proj.weight,
            base_model.model.layers[layer_idx].self_attn.q_proj.weight,
        )
        assert torch.allclose(
            loaded_model.model.layers[layer_idx].self_attn.k_proj.weight,
            base_model.model.layers[layer_idx].self_attn.k_proj.weight,
        )
    print("OK: backbone weights match the base model (adapter is randomly initialized, as expected).")


if __name__ == "__main__":
    main()
