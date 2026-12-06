import logging
from pathlib import Path
from typing import Tuple

import hydra
import wandb
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import SceneFilter
from navsim.common.dataloader import SceneLoader
from navsim.planning.training.agent_lightning_module import AgentLightningModule
from navsim.planning.training.dataset import CacheOnlyDataset, Dataset

from pytorch_lightning.callbacks import EarlyStopping
from pytorch_lightning.strategies import DDPStrategy


class KeepModelOnDeviceDDPStrategy(DDPStrategy):
    """
    DDPStrategy ("ddp") whose teardown leaves the model where it is. Lightning's Strategy.teardown copies the model of
    every rank to host memory when fit ends (pytorch_lightning/strategies/strategy.py, lightning_module.cpu()); with the
    4B VLM that is ~10 GB per rank at once, which OOM-killed the 4-GPU jobs after training (14929067/68: 15-16 GB peak
    per task vs ~4 GB during training). The process exits right after fit, so nothing needs the CPU copy. The
    optimizer states stay on the device too: their move to host memory (~0.8 GB per rank with LoRA + aux decoder)
    OOM-killed the 9-11 h aux runs 14933663/64 at the end, whose host memory had crept to 93-94% of 30G. DDP unwrapping
    and the accelerator teardown are unchanged.
    """

    def teardown(self) -> None:
        module = self.lightning_module
        optimizers = self._optimizers
        self._optimizers = []  # _optimizers_to_device(self.optimizers, cpu) in Strategy.teardown then moves nothing
        if module is not None:
            module.cpu = lambda: module  # instance attribute shadows nn.Module.cpu for this call only
        try:
            super().teardown()
        finally:
            self._optimizers = optimizers
            if module is not None:
                del module.cpu

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/training"
CONFIG_NAME = "default_training"


def build_datasets(cfg: DictConfig, agent: AbstractAgent) -> Tuple[Dataset, Dataset]:
    """
    Builds training and validation datasets from omega config
    :param cfg: omegaconf dictionary
    :param agent: interface of agents in NAVSIM
    :return: tuple for training and validation dataset
    """
    train_scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    if train_scene_filter.log_names is not None:
        train_scene_filter.log_names = [
            log_name for log_name in train_scene_filter.log_names if log_name in cfg.train_logs
        ]
    else:
        train_scene_filter.log_names = cfg.train_logs

    val_scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    if val_scene_filter.log_names is not None:
        val_scene_filter.log_names = [log_name for log_name in val_scene_filter.log_names if log_name in cfg.val_logs]
    else:
        val_scene_filter.log_names = cfg.val_logs

    data_path = Path(cfg.navsim_log_path)
    original_sensor_path = Path(cfg.original_sensor_path)

    train_scene_loader = SceneLoader(
        original_sensor_path=original_sensor_path,
        data_path=data_path,
        scene_filter=train_scene_filter,
        sensor_config=agent.get_sensor_config(),
    )

    val_scene_loader = SceneLoader(
        original_sensor_path=original_sensor_path,
        data_path=data_path,
        scene_filter=val_scene_filter,
        sensor_config=agent.get_sensor_config(),
    )

    train_data = Dataset(
        scene_loader=train_scene_loader,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        cache_path=cfg.cache_path,
        force_cache_computation=cfg.force_cache_computation,
    )

    val_data = Dataset(
        scene_loader=val_scene_loader,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        cache_path=cfg.cache_path,
        force_cache_computation=cfg.force_cache_computation,
    )

    return train_data, val_data


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Main entrypoint for training an agent.
    :param cfg: omegaconf dictionary
    """

    pl.seed_everything(cfg.seed, workers=True)
    logger.info(f"Global Seed set to {cfg.seed}")

    logger.info(f"Path where all results are stored: {cfg.output_dir}")

    logger.info("Building Agent")
    agent: AbstractAgent = instantiate(cfg.agent)
    
    # We do NOT call agent.initialize() here if we resume natively, 
    # since trainer.fit(ckpt_path=...) will load all the weights automatically.
    # If not resuming deeply via trainer (e.g. no ckpt_path), then initialize manually.
    is_resuming_same_phase = hasattr(cfg, "ckpt_path") and cfg.ckpt_path is not None
    
    if not is_resuming_same_phase:
        # If we are NOT doing a strict resume, we should initialize the agent.
        # This allows cross-phase weight loading (e.g., Phase 1 -> Phase 2) 
        # to proceed smoothly using your custom strict=False logic inside initialize().
        logger.info("Initializing agent manually (fresh start or cross-phase weight transfer)")
        agent.initialize()
    else:
        # Lightning's trainer.fit(ckpt_path=...) will overwrite the model state natively.
        logger.info(f"Resuming mid-phase run natively from {cfg.ckpt_path}. Skipping agent.initialize()")

    logger.info("Building Lightning Module")
    lightning_module = AgentLightningModule(
        agent=agent,
    )

    if cfg.use_cache_without_dataset:
        logger.info("Using cached data without building SceneLoader")
        assert (
            not cfg.force_cache_computation
        ), "force_cache_computation must be False when using cached data without building SceneLoader"
        assert (
            cfg.cache_path is not None
        ), "cache_path must be provided when using cached data without building SceneLoader"
        train_data = CacheOnlyDataset(
            cache_path=cfg.cache_path,
            feature_builders=agent.get_feature_builders(),
            target_builders=agent.get_target_builders(),
            log_names=cfg.train_logs,
        )
        val_data = CacheOnlyDataset(
            cache_path=cfg.cache_path,
            feature_builders=agent.get_feature_builders(),
            target_builders=agent.get_target_builders(),
            log_names=cfg.val_logs,
        )
    else:
        logger.info("Building SceneLoader")
        train_data, val_data = build_datasets(cfg, agent)

    logger.info("Building Datasets")
    train_dataloader = DataLoader(train_data, **cfg.dataloader.params, shuffle=True)
    logger.info("Num training samples: %d", len(train_data))
    val_dataloader = DataLoader(val_data, **cfg.dataloader.params, shuffle=False)
    logger.info("Num validation samples: %d", len(val_data))

    # The API key is read from the WANDB_API_KEY environment variable (or a prior `wandb login`).
    wandb.login()
    logger.info("Initializing WandB Logger")
    
    # Check if a wandb run ID is provided for resuming
    wandb_kwargs = {
        "project": "vision_llm_project",
        "name": cfg.experiment_name,
        "save_dir": cfg.output_dir
    }
    
    if hasattr(cfg, "wandb_id") and cfg.wandb_id is not None:
        wandb_kwargs["id"] = cfg.wandb_id
        wandb_kwargs["resume"] = "must"

    wandb_logger = WandbLogger(**wandb_kwargs)

    logger.info("Building Trainer")
    epoch_checkpoint = ModelCheckpoint(
        dirpath=f"{cfg.checkpoint.dirpath}/epochs",
        filename="epoch-{epoch:02d}",
        save_top_k=-1,
        every_n_epochs=1,
    )

    # The template used {val_loss}, which is not a logged key (the metric is val/loss), so names showed 0.00.
    best_model_checkpoint = ModelCheckpoint(
        dirpath=f"{cfg.checkpoint.dirpath}/best",
        filename="best-{epoch:02d}",
        save_top_k=1,
        monitor=cfg.checkpoint_monitor,
        mode="min",
    )

    early_stopping = EarlyStopping(
        monitor=cfg.checkpoint_monitor,
        patience=cfg.early_stopping_patience,  # Number of epochs with no improvement after which training will stop
        verbose=True,
        mode="min"
    )

    # Include early_stopping in your callbacks list
    trainer_params = dict(cfg.trainer.params)
    if trainer_params.get("strategy") == "ddp":
        trainer_params["strategy"] = KeepModelOnDeviceDDPStrategy()
    trainer = pl.Trainer(
        **trainer_params,
        callbacks=[best_model_checkpoint, epoch_checkpoint, early_stopping] + agent.get_training_callbacks(),
        logger=wandb_logger,
    )


    logger.info("Starting Training")
    
    fit_kwargs = {
        "model": lightning_module,
        "train_dataloaders": train_dataloader,
        "val_dataloaders": val_dataloader,
    }
    
    # If resuming natively via Pytorch Lightning, pass the checkpoint path
    if is_resuming_same_phase:
        logger.info(f"Passing ckpt_path to Lightning trainer: {cfg.ckpt_path}")
        fit_kwargs["ckpt_path"] = cfg.ckpt_path
        
    trainer.fit(**fit_kwargs)


if __name__ == "__main__":
    main()
