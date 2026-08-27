"""Phase 2: fine-tune both the domain-embedding adapter and the transformer
(via LoRA on q_proj/k_proj) of an ELM model.

IMPORTANT - multi-GPU machines: run this with CUDA_VISIBLE_DEVICES set to a
single GPU, e.g.:

    CUDA_VISIBLE_DEVICES=0 python train.py --datahome ... --output_dir ...

LlamaForEmbeddingLM.forward() takes `domain_embeddings` as a Python list of
tensors (one per <emb_token> occurrence in the batch), not a single padded
tensor. If more than one GPU is visible, HF Trainer auto-wraps the model in
torch.nn.DataParallel (since this script isn't launched via torchrun/
accelerate), and DataParallel's automatic input-scatter cannot split that
list correctly -- it reliably crashes with
`RuntimeError: CUDA error: an illegal memory access was encountered`
deep inside torch.nn.parallel.replicate. Restricting to one visible GPU
avoids the DataParallel wrap entirely (n_gpu=1) and this bug never triggers.
This is a real failure encountered while reproducing this pipeline, not a
hypothetical.

Usage:
    CUDA_VISIBLE_DEVICES=0 python train.py \
        --datahome ./data/encoded_100pct/ \
        --output_dir ./output/run1 \
        --checkpoint_path ./initial_elm_model \
        --batch_size 2
"""

import argparse
from src.model import LlamaForEmbeddingLM
from src.utils import collate_function_dynamic_padding
from datasets import Dataset
from transformers import TrainingArguments
from trl import SFTTrainer
from peft import LoraConfig, get_peft_model
import torch

def main():
    parser = argparse.ArgumentParser(description="Train a embedding language model.")
    parser.add_argument("--datahome", type=str, required=True, help="Path to the data directory (must contain encoded_train/ and encoded_dev/, trailing slash)")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save outputs")
    parser.add_argument("--batch_size", type=int, default=16, help="Per-device train batch size")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8, help="Number of gradient accumulation steps")
    parser.add_argument("--learning_rate", type=float, default=5e-4, help="Learning rate")
    parser.add_argument("--num_train_epochs", type=int, default=8, help="Number of training epochs")
    parser.add_argument("--eval_steps", type=int, default=100, help="Steps between evaluations")
    parser.add_argument("--save_steps", type=float, default=0.1, help="Fraction/count of steps between checkpoint saves")
    parser.add_argument("--checkpoint_path", type=str, default="initial_elm_model", help="Path to initial model checkpoint (initialize_model.py's --output_dir)")
    parser.add_argument("--optim", type=str, default="adamw_torch_fused", help="Optimizer name passed to TrainingArguments")
    parser.add_argument("--max_steps_override", type=int, default=None, help="Debug/smoke-test only: force a specific max_steps instead of computing it from num_train_epochs")
    args = parser.parse_args()

    # Load datasets
    training_dataset = Dataset.load_from_disk(args.datahome + "encoded_train")
    dev_dataset = Dataset.load_from_disk(args.datahome + "encoded_dev")

    # Initialize model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    elm = LlamaForEmbeddingLM.from_pretrained(
        args.checkpoint_path,
        torch_dtype=torch.bfloat16,
        device_map=device
    )

    # Define PEFT config
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj"],
        modules_to_save=["adapter"],
    )

    elm_lora = get_peft_model(elm, peft_config)
    print(elm_lora.print_trainable_parameters())

    # Calculate training steps
    effective_batch_size = args.batch_size * args.gradient_accumulation_steps
    num_training_steps = (args.num_train_epochs * len(training_dataset)) // effective_batch_size
    if args.max_steps_override is not None:
        num_training_steps = args.max_steps_override

    # Training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        logging_dir=args.output_dir + "/logs",
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        max_grad_norm=1.0,
        save_steps=args.save_steps,
        max_steps=num_training_steps,
        eval_steps=args.eval_steps,
        logging_steps=args.eval_steps,
        remove_unused_columns=False,
        bf16=True,
        optim=args.optim,
    )

    # Initialize trainer
    trainer = SFTTrainer(
        elm_lora,
        train_dataset=training_dataset,
        eval_dataset=dev_dataset,
        peft_config=peft_config,
        args=training_args,
        data_collator=collate_function_dynamic_padding,
        max_seq_length=2048,
    )

    # Start training
    trainer.train()

if __name__ == "__main__":
    main()
