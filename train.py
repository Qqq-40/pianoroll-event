import logging

import torch
from accelerate import Accelerator, DistributedDataParallelKwargs
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import get_cosine_schedule_with_warmup

from config import ModelConfig, TrainingConfig
from model import HierarchicalMusicTransformer
from piano_dataset import PianoDataset


def train(config: TrainingConfig) -> None:
    dataset = PianoDataset(config.data_dir, max_measures=config.max_measures)
    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=config.num_workers)
    model = HierarchicalMusicTransformer(ModelConfig())
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=config.lr_warmup_steps,
        num_training_steps=len(loader) * config.num_epochs,
    )
    accelerator = Accelerator(
        mixed_precision=config.mixed_precision,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        log_with="tensorboard",
        project_dir=str(config.tensorboard_log_dir),
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
    )
    model, optimizer, loader, scheduler = accelerator.prepare(model, optimizer, loader, scheduler)
    accelerator.init_trackers(config.run_name)
    step = 0
    try:
        for epoch in range(1, config.num_epochs + 1):
            model.train()
            progress = tqdm(
                loader,
                desc=f"Epoch {epoch}",
                disable=not (config.enable_progress and accelerator.is_local_main_process),
            )
            for tokens in progress:
                with accelerator.accumulate(model):
                    loss = model(tokens).loss
                    accelerator.backward(loss)
                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                if config.enable_progress or step % 10 == 0:
                    metrics = {"loss": loss.detach().item(), "lr": scheduler.get_last_lr()[0]}
                    if config.enable_progress:
                        progress.set_postfix(**metrics)
                    if step % 10 == 0:
                        accelerator.log(metrics, step=step)
                step += 1

            if epoch % config.save_model_epochs == 0 or epoch == config.num_epochs:
                accelerator.wait_for_everyone()
                if accelerator.is_main_process:
                    path = f"{config.output_dir}_epoch_{epoch}"
                    accelerator.unwrap_model(model).save_pretrained(path)
                    logging.info("Saved checkpoint for epoch %d.", epoch)
    finally:
        accelerator.end_training()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train(TrainingConfig())
