
import hydra
from omegaconf import DictConfig, OmegaConf
import time
import os
from uuid import uuid4
import torch
import logging
import datetime
from hydra.utils import get_original_cwd

from torch import distributed as dist
from torch.utils.data import DataLoader

from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.callbacks import ModelCheckpoint

from src.dataloader import common
from src.utils import data_utils
from src.utils.utils import exists, load_pickle, AggregatedPredictionWriterCallback
from src.models.pl_modules import InferencePredictionsLoggerXFormer
from src.pipelines import initializer
from src.models.xtransformer import XTransformerTrainer
from src.pipelines.inference import compute_map, load_model_from_chkpt

# cuDNN speed settings (non-deterministic but faster)
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = True


# =========================
# Rank helpers (robust for DDP / torchrun / spawn)
# =========================
def _is_distributed() -> bool:
    # Important: env vars may exist even before dist.init_process_group()
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def _get_rank() -> int:
    # Prefer env var; fallback to dist if available
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))


def _get_world_size() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size()
    return int(os.environ.get("WORLD_SIZE", "1"))


def _is_rank0() -> bool:
    return _get_rank() == 0


def _setup_logger(name: str = __name__) -> logging.Logger:
    """
    Console logger that prints ONLY on rank0 to avoid duplicated logs in multi-GPU/DDP.
    Avoids duplicate handlers in interactive contexts.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    if logger.handlers:
        for h in list(logger.handlers):
            logger.removeHandler(h)

    if _is_rank0():
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        logger.propagate = False
    else:
        logger.addHandler(logging.NullHandler())
        logger.propagate = False

    return logger


def _add_file_handler(logger: logging.Logger, log_path: str) -> None:
    """Add a file handler on rank0 only."""
    if not _is_rank0():
        return
    # Prevent duplicate file handlers
    for h in logger.handlers:
        if isinstance(h, logging.FileHandler) and getattr(h, "baseFilename", None) == os.path.abspath(log_path):
            return

    fh = logging.FileHandler(log_path)
    fh.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    fh.setFormatter(formatter)
    logger.addHandler(fh)


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _make_run_id(cfg: DictConfig) -> str:
    """
    Simple run id for checkpoint folder name: exp + time
    Example: exp_20260106-010203
    You can set cfg.meta.exp_name in your yaml; otherwise defaults to "exp".
    """
    exp_name = str(cfg.meta.get("exp_name", "exp"))
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{exp_name}_{ts}"


def _broadcast_run_id(work_dir: str, cfg: DictConfig, logger: logging.Logger) -> str:
    """
    Ensure ALL ranks share the same run_id.
    Implementation uses a small file in the original working directory.
    """
    run_id_file = os.path.join(work_dir, ".run_id.txt")

    if _is_rank0():
        run_id = _make_run_id(cfg)
        with open(run_id_file, "w") as f:
            f.write(run_id)
        logger.info(f"Run ID (rank0): {run_id}")
    else:
        # Wait for rank0 to create the file
        t0 = time.time()
        while not os.path.exists(run_id_file):
            time.sleep(0.2)
            if time.time() - t0 > 120:
                raise TimeoutError(f"Timed out waiting for rank0 to write {run_id_file}")

        with open(run_id_file, "r") as f:
            run_id = f.read().strip()

    return run_id


@hydra.main(config_path="./config/", config_name="LRSAMap.yaml")
def main(cfg: DictConfig) -> None:
    logger = _setup_logger(__name__)

    # Resolve config (for logging)
    wconf = OmegaConf.to_container(cfg, resolve=True)

    rank = _get_rank()
    world_size = _get_world_size()
    if _is_rank0():
        logger.info(f"Distributed (env-based): {_is_distributed()} | rank={rank}/{world_size}")

    # Seed
    seed_everything(int(cfg.meta.seed))

    # Root path outside Hydra run dir
    root_path = get_original_cwd()

    # -----------------------------
    # Dataset
    # -----------------------------
    ds, valid_ds, test_ds = common.dataset_loader(cfg, module_root_path=root_path)
    collate_fn = data_utils.collate_fn_multipolygon

    if cfg.meta.subset_training:
        ds = common.get_subset_dataset(ds, num_samples=int(cfg.meta.num_examples_in_subset))
        valid_ds = common.get_subset_dataset(valid_ds, num_samples=1000)

    ds_key = next(iter(cfg.dataset))
    random_shuffle_dataset = bool(cfg.dataset.get(ds_key).get("random_shuffle", False))
    random_cycle_dataset = bool(cfg.dataset.get(ds_key).get("cycle_start_token", False))

    train_batch = None
    val_batch = None

    if cfg.meta.task != "inference":
        if _is_rank0():
            logger.info(f"SHUFFLING DATASET: {random_shuffle_dataset}, CYCLE START TOKEN: {random_cycle_dataset}")

        ds = DataLoader(
            ds,
            batch_size=int(cfg.meta.batch_size),
            collate_fn=lambda x: collate_fn(
                x,
                random_shuffle=random_shuffle_dataset,
                cycle_start_token=random_cycle_dataset,
                max_seq_len=cfg.model.transformer_xformer.decoder.get("max_seq_len", None),
            ),
            shuffle=True,
            drop_last=False,
            pin_memory=True,
            num_workers=int(cfg.meta.num_workers),
        )

        valid_ds = DataLoader(
            valid_ds,
            batch_size=int(cfg.meta.valid_batch_size),
            collate_fn=lambda x: collate_fn(
                x,
                max_seq_len=cfg.model.transformer_xformer.decoder.get("max_seq_len", None),
            ),
            shuffle=False,
            drop_last=False,
            pin_memory=True,
            num_workers=max(0, int(cfg.meta.num_workers // 2)),
        )

        # debug batches only on rank0
        if _is_rank0():
            train_batch = next(iter(ds))
            val_batch = next(iter(valid_ds))

    # -----------------------------
    # Model
    # -----------------------------
    encoder, decoder = initializer.get_model(cfg)

    ext_embedings = cfg.model.transformer_xformer.get("custom_embeddings_params").get("type_of_embeddings")
    use_custom_embeddings = bool(cfg.model.transformer_xformer.get("custom_embeddings", False))
    global_context = bool(("global" in ext_embedings) and use_custom_embeddings)

    if _is_rank0() and global_context:
        logger.info(f"Using global context embeddings: {ext_embedings}")

    plyformer = XTransformerTrainer(
        encoder=encoder,
        decoder=decoder,
        lr=float(cfg.meta.learning_rate),
        warmup_steps=int(cfg.meta.warmup_steps),
        encoder_backbone=cfg.model.transformer_xformer.backbone,
        global_context=global_context,
        normalize_images=bool(cfg.model.transformer_xformer.get("normalize_images", False)),
    )

    # -----------------------------
    # Output dirs: ONE shared run_id (exp + time)
    # -----------------------------
    work_dir = get_original_cwd()
    run_id = _broadcast_run_id(work_dir, cfg, logger)

    ckpt_root = os.path.join(work_dir, "ckpts")
    outckpt_dir = os.path.join(ckpt_root, run_id)

    if _is_rank0():
        _ensure_dir(outckpt_dir)
        with open(os.path.join(outckpt_dir, "config.yaml"), "w") as f:
            f.write(OmegaConf.to_yaml(cfg))
        _add_file_handler(logger, os.path.join(outckpt_dir, "train.log"))

    # If dist is initialized later, barrier is not available here; do a simple sync wait.
    if not _is_rank0():
        t0 = time.time()
        while not os.path.isdir(outckpt_dir):
            time.sleep(0.2)
            if time.time() - t0 > 120:
                raise TimeoutError(f"Timed out waiting for checkpoint dir: {outckpt_dir}")

    # -----------------------------
    # TRAIN (no wandb, use simple CSV logger)
    # -----------------------------
    if "train" in str(cfg.meta.task):
        csv_logger = None
        if _is_rank0():
            # Writes metrics to: outckpt_dir/lightning_logs/version_0/metrics.csv
            csv_logger = CSVLogger(save_dir=outckpt_dir, name="lightning_logs")

        checkpoint_callback = ModelCheckpoint(
            dirpath=outckpt_dir,            # all ranks point to same dir
            filename="epoch{epoch}",
            save_last=True,
            save_top_k=-1,
            save_on_train_epoch_end=True,
            every_n_epochs=20,
        )

        grad_clip = float(cfg.meta.grad_clipping_val)

        trainer = Trainer(
            default_root_dir=outckpt_dir,   # IMPORTANT: avoid per-rank default folders
            max_epochs=int(cfg.meta.num_epochs),
            devices=int(cfg.meta.num_gpus),
            check_val_every_n_epoch=int(cfg.meta.check_val_n_epochs),
            strategy=cfg.meta.distributed_backend,
            enable_checkpointing=True,
            callbacks=[checkpoint_callback],
            logger=csv_logger if _is_rank0() else None,
            gradient_clip_val=grad_clip,
            gradient_clip_algorithm="norm",
            precision=cfg.meta.precision,
            max_steps=int(cfg.meta.get("max_steps", -1)),
        )

        if bool(cfg.meta.restore_from_checkpoint):
            plyformer, model_config = load_model_from_chkpt(
                out_ckpt_dir="./ckpts/",
                model_id=cfg.meta.chkpt_local_path_name,
                use_latest=bool(cfg.meta.chkpt_use_latest),
                cfg=cfg if bool(cfg.meta.use_untrained_config) else None,
            )
            cfg.model = model_config.model
            plyformer.greedy = cfg.meta.inf_type

        trainer.fit(plyformer, ds)

        # Save final checkpoint only on rank0
        if _is_rank0():
            trainer.save_checkpoint(os.path.join(outckpt_dir, "final.ckpt"))
            logger.info(f"Training finished. Checkpoints/logs saved in: {outckpt_dir}")

        # Optional cleanup of run_id marker file
        if _is_rank0():
            run_id_file = os.path.join(work_dir, ".run_id.txt")
            if os.path.exists(run_id_file):
                os.remove(run_id_file)

        return

    # -----------------------------
    # TEST / INFERENCE (原先wandb相关内容已移除；如需启用可继续沿用原逻辑)
    # -----------------------------
    # 你可以在这里按需恢复 test/inference 逻辑，并同样使用 CSVLogger 或者直接 logger.info + 保存csv/pkl。


if __name__ == "__main__":
    main()

