from pathlib import Path
from typing import List
import sys
sys.path.append('.')
import re
import hydra
import numpy as np
import torch
import omegaconf
import pytorch_lightning as pl
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import seed_everything, Callback
from pytorch_lightning.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from pytorch_lightning.loggers import WandbLogger

from src.common.utils import log_hyperparameters, PROJECT_ROOT

import wandb
import copy


def select_resume_checkpoint(run_dir: Path):
    """Select a checkpoint to resume from without assuming one filename style."""
    ckpts = list(run_dir.glob("*.ckpt"))
    if not ckpts:
        return None

    last_ckpt = run_dir / "last.ckpt"
    if last_ckpt.exists():
        return str(last_ckpt)

    parsed = []
    for ckpt in ckpts:
        match = re.search(r"epoch[=-](\d+)", ckpt.name)
        if match is not None:
            parsed.append((int(match.group(1)), ckpt))

    if not parsed:
        return None

    parsed.sort(key=lambda item: item[0])
    return str(parsed[-1][1])


class EMACallback(Callback):
    """Exponential Moving Average callback for model parameters."""

    def __init__(self, decay: float = 0.999):
        super().__init__()
        self.decay = decay
        self.shadow = {}
        self.backup = {}

    def on_fit_start(self, trainer, pl_module):
        for name, param in pl_module.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        for name, param in pl_module.named_parameters():
            if param.requires_grad:
                self.shadow[name].mul_(self.decay).add_(param.data, alpha=1.0 - self.decay)

    def on_validation_epoch_start(self, trainer, pl_module):
        # Swap to EMA weights for validation
        for name, param in pl_module.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def on_validation_epoch_end(self, trainer, pl_module):
        # Restore training weights
        for name, param in pl_module.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = {}

    def on_test_epoch_start(self, trainer, pl_module):
        # Use EMA weights for testing
        for name, param in pl_module.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def on_test_epoch_end(self, trainer, pl_module):
        for name, param in pl_module.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = {}

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        # Save EMA weights in checkpoint
        checkpoint['ema_shadow'] = self.shadow

    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        if 'ema_shadow' in checkpoint:
            self.shadow = checkpoint['ema_shadow']


class SupercellCurriculumCallback(Callback):
    """Pass the current epoch to epoch-aware training datasets."""

    def on_train_epoch_start(self, trainer, pl_module):
        datamodule = getattr(trainer, "datamodule", None)
        dataset = getattr(datamodule, "train_dataset", None)
        if hasattr(dataset, "set_epoch"):
            dataset.set_epoch(trainer.current_epoch)


def build_callbacks(cfg: DictConfig) -> List[Callback]:
    callbacks: List[Callback] = []

    if "lr_monitor" in cfg.logging:
        hydra.utils.log.info("Adding callback <LearningRateMonitor>")
        callbacks.append(
            LearningRateMonitor(
                logging_interval=cfg.logging.lr_monitor.logging_interval,
                log_momentum=cfg.logging.lr_monitor.log_momentum,
            )
        )

    if "early_stopping" in cfg.train:
        hydra.utils.log.info("Adding callback <EarlyStopping>")
        callbacks.append(
            EarlyStopping(
                monitor=cfg.train.monitor_metric,
                mode=cfg.train.monitor_metric_mode,
                patience=cfg.train.early_stopping.patience,
                verbose=cfg.train.early_stopping.verbose,
            )
        )

    if "model_checkpoints" in cfg.train:
        hydra.utils.log.info("Adding callback <ModelCheckpoint: best/last>")
        callbacks.append(
            ModelCheckpoint(
                dirpath=Path(HydraConfig.get().run.dir),
                filename="best-{epoch:04d}-{step}",
                monitor=cfg.train.monitor_metric,
                mode=cfg.train.monitor_metric_mode,
                save_top_k=cfg.train.model_checkpoints.save_top_k,
                verbose=cfg.train.model_checkpoints.verbose,
                save_last=cfg.train.model_checkpoints.save_last,
            )
        )
        every_n_epochs = cfg.train.model_checkpoints.get("every_n_epochs", None)
        if every_n_epochs is not None and every_n_epochs > 0:
            hydra.utils.log.info(
                f"Adding callback <ModelCheckpoint: every {every_n_epochs} epochs>"
            )
            callbacks.append(
                ModelCheckpoint(
                    dirpath=Path(HydraConfig.get().run.dir),
                    filename="epoch-{epoch:04d}-{step}",
                    monitor=None,
                    save_top_k=-1,
                    verbose=cfg.train.model_checkpoints.verbose,
                    save_last=False,
                    every_n_epochs=every_n_epochs,
                    save_on_train_epoch_end=True,
                )
            )

    if cfg.optim.get("use_ema", False):
        hydra.utils.log.info("Adding callback <EMACallback>")
        callbacks.append(
            EMACallback(decay=cfg.optim.get("ema_decay", 0.999))
        )

    if cfg.data.get("supercell_curriculum", {}).get("enabled", False):
        hydra.utils.log.info("Adding callback <SupercellCurriculumCallback>")
        callbacks.append(SupercellCurriculumCallback())

    return callbacks


def run(cfg: DictConfig) -> None:
    """
    Generic train loop

    :param cfg: run configuration, defined by Hydra in /conf
    """
    if cfg.train.deterministic:
        seed_everything(cfg.train.random_seed)

    if cfg.train.pl_trainer.fast_dev_run:
        hydra.utils.log.info(
            f"Debug mode <{cfg.train.pl_trainer.fast_dev_run=}>. "
            f"Forcing debugger friendly configuration!"
        )
        # Debuggers don't like GPUs nor multiprocessing
        cfg.train.pl_trainer.gpus = 0
        cfg.data.datamodule.num_workers.train = 0
        cfg.data.datamodule.num_workers.val = 0
        cfg.data.datamodule.num_workers.test = 0

        # Switch wandb mode to offline to prevent online logging
        cfg.logging.wandb.mode = "offline"

    # Hydra run directory
    hydra_dir = Path(HydraConfig.get().run.dir)

    # Instantiate datamodule
    hydra.utils.log.info(f"Instantiating <{cfg.data.datamodule._target_}>")
    datamodule: pl.LightningDataModule = hydra.utils.instantiate(
        cfg.data.datamodule, _recursive_=False
    )

    # Instantiate model
    hydra.utils.log.info(f"Instantiating <{cfg.model._target_}>")
    model: pl.LightningModule = hydra.utils.instantiate(
        cfg.model,
        optim=cfg.optim,
        data=cfg.data,
        logging=cfg.logging,
        _recursive_=False,
    )

    # Pass scaler from datamodule to model
    hydra.utils.log.info(f"Passing scaler from datamodule to model <{datamodule.scaler}>")
    if datamodule.scaler is not None:
        model.lattice_scaler = datamodule.lattice_scaler.copy()
        model.scaler = datamodule.scaler.copy()
    torch.save(datamodule.lattice_scaler, hydra_dir / 'lattice_scaler.pt')
    torch.save(datamodule.scaler, hydra_dir / 'prop_scaler.pt')
    # Instantiate the callbacks
    callbacks: List[Callback] = build_callbacks(cfg=cfg)

    # Logger instantiation/configuration
    wandb_logger = None
    if "wandb" in cfg.logging:
        hydra.utils.log.info("Instantiating <WandbLogger>")
        wandb_config = cfg.logging.wandb
        wandb_logger = WandbLogger(
            **wandb_config,
            settings=wandb.Settings(start_method="fork"),
            tags=cfg.core.tags,
        )
        hydra.utils.log.info("W&B is now watching <{cfg.logging.wandb_watch.log}>!")
        wandb_logger.watch(
            model,
            log=cfg.logging.wandb_watch.log,
            log_freq=cfg.logging.wandb_watch.log_freq,
        )

    # Store the YaML config separately into the wandb dir
    yaml_conf: str = OmegaConf.to_yaml(cfg=cfg)
    (hydra_dir / "hparams.yaml").write_text(yaml_conf)

    # Load checkpoint (if exist)
    ckpt = select_resume_checkpoint(hydra_dir)
    if ckpt is not None:
        hydra.utils.log.info(f"found checkpoint: {ckpt}")
          
    hydra.utils.log.info("Instantiating the Trainer")
    trainer = pl.Trainer(
        default_root_dir=hydra_dir,
        logger=wandb_logger,
        callbacks=callbacks,
        deterministic=cfg.train.deterministic,
        check_val_every_n_epoch=cfg.logging.val_check_interval,
        resume_from_checkpoint=ckpt,
        **cfg.train.pl_trainer,
    )

    log_hyperparameters(trainer=trainer, model=model, cfg=cfg)

    hydra.utils.log.info("Starting training!")
    trainer.fit(model=model, datamodule=datamodule)

    hydra.utils.log.info("Starting testing!")
    trainer.test(datamodule=datamodule)

    # Logger closing to release resources/avoid multi-run conflicts
    if wandb_logger is not None:
        wandb_logger.experiment.finish()


@hydra.main(config_path=str(PROJECT_ROOT / "conf"), config_name="default")
def main(cfg: omegaconf.DictConfig):
    run(cfg)


if __name__ == "__main__":
    main()
