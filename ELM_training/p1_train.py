"""Phase 1: fine-tune only the domain-embedding adapter of an ELM model
(everything else, including the transformer backbone, stays frozen).

Same single-GPU caveat as train.py applies here -- see the note at the top of
train.py for why CUDA_VISIBLE_DEVICES must be restricted to one GPU.

Usage:
    CUDA_VISIBLE_DEVICES=0 python p1_train.py \
        --datahome ./data/encoded_100pct/ \
        --output_dir ./output/p1_run1 \
        --checkpoint_path ./initial_elm_model
"""

import argparse
from src.model import LlamaForEmbeddingLM
from src.utils import count_trainable_parameters, collate_function_dynamic_padding
from datasets import Dataset
from trl import SFTTrainer, SFTConfig
import torch

def main():
    parser = argparse.ArgumentParser(description="Train Phase 1 (adapter only) of the embedding language model.")
    parser.add_argument("--datahome", type=str, required=True, help="Path to the data directory (must contain encoded_train/ and encoded_dev/, trailing slash)")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save outputs")
    parser.add_argument("--batch_size", type=int, default=4, help="Per-device train batch size")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8, help="Number of gradient accumulation steps")
    parser.add_argument("--learning_rate", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--num_train_epochs", type=float, default=1, help="Number of training epochs")
    parser.add_argument("--eval_steps", type=int, default=100, help="Steps between evaluations")
    parser.add_argument("--save_steps", type=float, default=0.5, help="Fraction/count of steps between checkpoint saves")
    parser.add_argument("--checkpoint_path", type=str, default="initial_elm_model", help="Path to initial model checkpoint (initialize_model.py's --output_dir)")
    args = parser.parse_args()

    # load datasets
    # NOTE: "encoded_train" (not "encoded_training") -- matches prepare_dataset.py's
    # output naming and train.py; the original open-elm-main p1_train.py looked for
    # "encoded_training" here, which is a dead path against that same prep script.
    training_dataset = Dataset.load_from_disk(args.datahome + "encoded_train")
    dev_dataset = Dataset.load_from_disk(args.datahome + "encoded_dev")

    # load pre-trained model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    elm = LlamaForEmbeddingLM.from_pretrained(
        args.checkpoint_path,
        torch_dtype=torch.bfloat16,
        device_map=device)

    print("All parameters that require grad:{}".format(count_trainable_parameters(elm)))

    # freeze everything but the adapter
    for param in elm.model.parameters():
        param.requires_grad = False
    for param in elm.lm_head.parameters():
        param.requires_grad = False
    for param in elm.adapter.parameters():
        param.requires_grad = True

    print("After freezing, now the number of parameters that require grad:{}".format(count_trainable_parameters(elm)))

    # Calculate training steps
    effective_batch_size = args.batch_size * args.gradient_accumulation_steps
    num_training_steps = (args.num_train_epochs * len(training_dataset)) // effective_batch_size

    sft_config = SFTConfig(
        output_dir = args.output_dir,
        logging_dir= args.output_dir + "/logs",
        per_device_train_batch_size = args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        save_steps = args.save_steps,
        max_steps = num_training_steps,
        eval_steps=args.eval_steps,
        logging_steps = args.eval_steps,
        remove_unused_columns=False,
        max_seq_length=2048,
        bf16=True,
    )

    trainer = SFTTrainer(
        elm,
        train_dataset=training_dataset,
        eval_dataset=dev_dataset,
        args=sft_config,
        data_collator=collate_function_dynamic_padding
    )

    trainer.train()

if __name__ == "__main__":
    main()
