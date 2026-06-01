"""Main training loop for AR, D3PM, and MDLM models."""

import os
import sys
import time
import math
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

from src.config import load_config, ExperimentConfig
from src.utils import set_seed, count_parameters, get_lr_multiplier, save_checkpoint, bits_per_char
from src.data.text_dataset import build_dataset
from src.models.ar_model import ARModel
from src.models.d3pm import D3PM
from src.models.mdlm import MDLM


def build_model(config: ExperimentConfig):
    """Build model based on config.model_type."""
    common = dict(
        vocab_size=config.data.vocab_size,
        d_model=config.model.d_model,
        n_heads=config.model.n_heads,
        n_layers=config.model.n_layers,
        d_ff=config.model.d_ff,
        dropout=config.model.dropout,
        max_seq_len=config.model.max_seq_len,
    )
    if config.model_type == "autoregressive":
        return ARModel(**common)
    elif config.model_type == "d3pm_uniform":
        return D3PM(
            transition_type="uniform",
            n_timesteps=config.diffusion.n_timesteps,
            beta_schedule=config.diffusion.beta_schedule,
            beta_start=config.diffusion.beta_start,
            beta_end=config.diffusion.beta_end,
            **common,
        )
    elif config.model_type == "d3pm_absorbing":
        return D3PM(
            transition_type="absorbing",
            n_timesteps=config.diffusion.n_timesteps,
            beta_schedule=config.diffusion.beta_schedule,
            beta_start=config.diffusion.beta_start,
            beta_end=config.diffusion.beta_end,
            **common,
        )
    elif config.model_type == "mdlm":
        return MDLM(
            n_timesteps=config.diffusion.n_timesteps,
            mask_token_id=config.diffusion.mask_token_id,
            **common,
        )
    raise ValueError(f"Unknown model type: {config.model_type}")


def train(config: ExperimentConfig):
    set_seed(config.seed)
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")

    # Data
    train_ds, val_ds, tokenizer = build_dataset(config)
    train_loader = train_ds.get_dataloader(config.training.batch_size, shuffle=True)
    val_loader = val_ds.get_dataloader(config.training.batch_size, shuffle=False)

    # Model
    model = build_model(config).to(device)
    n_params = count_parameters(model)
    print(f"Model: {config.model_type} | Params: {n_params:,} | Device: {device}")

    # Optimizer
    optimizer = AdamW(model.parameters(), lr=config.training.learning_rate,
                      weight_decay=config.training.weight_decay)
    scheduler = LambdaLR(
        optimizer,
        lr_lambda=lambda step: get_lr_multiplier(
            step, config.training.warmup_steps, config.training.max_steps,
            config.training.lr_scheduler),
    )

    # Logging
    if config.logging.use_wandb:
        import wandb
        run_name = f"{config.model_type}_noise{config.noise.noise_rate}_{config.noise.noise_type}"
        wandb.init(project=config.logging.project, name=run_name, config=vars(config))
        wandb.run.summary["n_params"] = n_params

    # Training loop
    model.train()
    step = 0
    running_loss = 0.0
    log_start = time.time()

    data_iter = iter(train_loader)
    pbar = tqdm(total=config.training.max_steps, desc=f"Training {config.model_type}")

    while step < config.training.max_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        input_ids = batch[0].to(device)
        target_ids = batch[1].to(device)

        # For AR: input_ids is already shifted in compute_loss
        # For diffusion: input_ids is the noisy version, target_ids is clean
        if config.model_type == "autoregressive":
            loss_dict = model.compute_loss(input_ids)
        else:
            # Diffusion models take clean data and handle noising internally
            loss_dict = model.compute_loss(target_ids)

        loss = loss_dict["loss"]
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.grad_clip)
        optimizer.step()
        scheduler.step()

        running_loss += loss.item()
        step += 1
        pbar.update(1)

        # Logging
        if step % config.training.log_every == 0:
            avg_loss = running_loss / config.training.log_every
            bpc = bits_per_char(avg_loss)
            lr = optimizer.param_groups[0]["lr"]
            elapsed = time.time() - log_start
            tokens_per_sec = config.training.batch_size * config.data.seq_len * config.training.log_every / elapsed

            pbar.set_postfix(loss=f"{avg_loss:.4f}", bpc=f"{bpc:.3f}", lr=f"{lr:.2e}")

            if config.logging.use_wandb:
                import wandb
                wandb.log({
                    "train/loss": avg_loss, "train/bpc": bpc,
                    "train/lr": lr, "train/tokens_per_sec": tokens_per_sec,
                    "train/step": step,
                })

            running_loss = 0.0
            log_start = time.time()

        # Evaluation
        if step % config.training.eval_every == 0:
            eval_loss = evaluate(model, val_loader, device, config.model_type)
            bpc = bits_per_char(eval_loss)
            print(f"\n[Step {step}] Eval loss: {eval_loss:.4f} | BPC: {bpc:.3f}")
            if config.logging.use_wandb:
                import wandb
                wandb.log({"eval/loss": eval_loss, "eval/bpc": bpc, "train/step": step})
            model.train()

        # Checkpoint
        if step % config.training.save_every == 0:
            ckpt_dir = config.training.checkpoint_dir
            os.makedirs(ckpt_dir, exist_ok=True)
            path = os.path.join(ckpt_dir, f"{config.model_type}_step{step}.pt")
            save_checkpoint(model, optimizer, step, path)
            print(f"Checkpoint saved: {path}")

    pbar.close()

    # Save final
    ckpt_dir = config.training.checkpoint_dir
    os.makedirs(ckpt_dir, exist_ok=True)
    final_path = os.path.join(ckpt_dir, f"{config.model_type}_final.pt")
    save_checkpoint(model, optimizer, step, final_path)
    print(f"Training complete. Final model: {final_path}")

    if config.logging.use_wandb:
        import wandb
        wandb.finish()

    return model


@torch.no_grad()
def evaluate(model, val_loader, device, model_type):
    model.eval()
    total_loss = 0.0
    n_batches = 0
    for batch in val_loader:
        input_ids = batch[0].to(device)
        target_ids = batch[1].to(device)
        if model_type == "autoregressive":
            loss_dict = model.compute_loss(input_ids)
        else:
            loss_dict = model.compute_loss(target_ids)
        total_loss += loss_dict["loss"].item()
        n_batches += 1
        if n_batches >= 50:  # cap eval batches for speed
            break
    return total_loss / max(n_batches, 1)


if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else "code/configs/ar.yaml"
    config = load_config(config_path)
    train(config)
