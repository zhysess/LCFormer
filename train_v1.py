import hydra
from omegaconf import DictConfig, OmegaConf
import time
import os
from uuid import uuid4
import torch
import logging
import datetime
from hydra.utils import get_original_cwd
import wandb
from torch import distributed as dist
from torch.utils.data import DataLoader

from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, Callback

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


def _is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def _get_rank() -> int:
    return dist.get_rank() if _is_distributed() else 0


def _get_world_size() -> int:
    return dist.get_world_size() if _is_distributed() else 1


def _is_rank0() -> bool:
    return _get_rank() == 0


def _setup_logger(name: str = __name__) -> logging.Logger:
    """
    Create a console logger that prints ONLY on rank0 to avoid duplicated logs in multi-GPU/DDP.
    Also avoids adding duplicate handlers when re-entering in interactive contexts.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # Remove existing handlers to prevent duplicates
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
        # Silence non-rank0 processes
        logger.addHandler(logging.NullHandler())
        logger.propagate = False

    return logger


def _make_run_id(cfg: DictConfig) -> str:
    """
    Simple and unique run id. Keeps names short while still distinguishing experiments.
    Example: dsname_xformer_s1234_a0_20260105-101530_ab12cd
    """
    dataset_name = next(iter(cfg.dataset))
    mod = next(iter(cfg.model))
    seed = int(cfg.meta.seed)
    appendix = str(cfg.meta.get("appendix", ""))
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    short = str(uuid4())[:6]

    # keep it short but informative
    run_id = f"{dataset_name}_{mod}_s{seed}"
    if appendix != "":
        run_id += f"_a{appendix}"
    run_id += f"_{ts}_{short}"
    return run_id


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


@hydra.main(config_path="./config/", config_name="LRSAMap.yaml")
def main(cfg: DictConfig) -> None:
    ########################################################
    ############## Rank-aware logging init #################
    ########################################################
    logger = _setup_logger(__name__)

    ########################################################
    ########### Configuration initialization ###############
    ########################################################
    # Proper resolve
    wconf = OmegaConf.to_container(cfg, resolve=True)

    # Make wandb more robust in multi-process contexts
    os.environ["WANDB_START_METHOD"] = "thread"

    rank = _get_rank()
    world_size = _get_world_size()

    if _is_rank0():
        logger.info(f"Distributed initialized: {_is_distributed()} | rank={rank}/{world_size}")

    ########################################################
    ############## Dataset initialization ##################
    ########################################################
    seed_everything(int(cfg.meta.seed))

    root_path = get_original_cwd()
    os.environ["WANDB_DIR"] = "./wandb/"

    ds, valid_ds, test_ds = common.dataset_loader(cfg, module_root_path=root_path)
    collate_fn = data_utils.collate_fn_multipolygon

    if cfg.meta.subset_training:
        ds = common.get_subset_dataset(ds, num_samples=int(cfg.meta.num_examples_in_subset))
        valid_ds = common.get_subset_dataset(valid_ds, num_samples=1000)

    # dataset-level options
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

        # Only fetch debug batches on rank0 to avoid repeated work/logs
        if _is_rank0():
            train_batch = next(iter(ds))
            val_batch = next(iter(valid_ds))

    ########################################################
    ############## Model initialization ####################
    ########################################################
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

    ########################################################
    ######### Output naming: short but unique ##############
    ########################################################
    run_id = _make_run_id(cfg)

    # single experiment directory (rank0 creates)
    ckpt_root = os.path.join(get_original_cwd(), "ckpts")
    outckpt_dir = os.path.join(ckpt_root, run_id)
    if _is_rank0():
        _ensure_dir(outckpt_dir)
        # save config for reference
        with open(os.path.join(outckpt_dir, "config.yaml"), "w") as f:
            f.write(OmegaConf.to_yaml(cfg))

    # Make sure other ranks wait for directory creation
    if _is_distributed():
        dist.barrier()

    ########################################################
    #################### TRAIN #############################
    ########################################################
    wandb_logger = None

    if "train" in str(cfg.meta.task):
        # Only initialize WandbLogger on rank 0
        if _is_rank0():
            wandb_logger = WandbLogger(
                log_model=True,
                project="Geoformer",
                name=run_id,
                group="zhysess-peking-university",
                job_type=cfg.meta.job_type,
                config=wconf,
                reinit=True,
            )
            wandb_logger.watch(plyformer)
        else:
            wandb_logger = None

        # checkpointing: simple filenames
        checkpoint_callback = ModelCheckpoint(
            dirpath=outckpt_dir,
            filename="epoch{epoch}",
            save_last=True,
            save_top_k=-1,
            save_on_train_epoch_end=True,
            every_n_epochs=20,
        )

        grad_clip = float(cfg.meta.grad_clipping_val)

        trainer = Trainer(
            max_epochs=int(cfg.meta.num_epochs),
            devices=int(cfg.meta.num_gpus),
            check_val_every_n_epoch=int(cfg.meta.check_val_n_epochs),
            strategy=cfg.meta.distributed_backend,
            enable_checkpointing=True,
            callbacks=[
                checkpoint_callback,
                # Enable as needed:
                # EarlyStopping(monitor="val_loss", patience=int(cfg.meta.patience)),
                # InferencePredictionsLoggerXFormer(
                #     val_batch=val_batch,
                #     train_batch=train_batch,
                #     greedy=cfg.meta.inf_type,
                #     external_embeddings=cfg.model.transformer_xformer.get("custom_embeddings"),
                #     multi_object_visuals=True,
                #     multi_object_embeddings=global_context,
                #     stop_token=3,
                #     max_seq_len=cfg.model.transformer_xformer.decoder.get("max_seq_len", 100),
                #     num_obj_embeds=cfg.model.transformer_xformer.get("custom_embeddings_params").get("num_obj_embeds", 0),
                # ),
            ],
            logger=wandb_logger,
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

        # Save a final checkpoint with a simple name only on rank0
        if _is_rank0():
            trainer.save_checkpoint(os.path.join(outckpt_dir, "final.ckpt"))

        if "test" not in str(cfg.meta.task) and _is_rank0():
            wandb.finish()

        # Clean up DDP so hydra multirun doesn't poison environment
        if _is_distributed():
            dist.destroy_process_group()

        envs = (
            "LOCAL_RANK",
            "NODE_RANK",
            "WORLD_SIZE",
            "MASTER_ADDR",
            "MASTER_PORT",
            "PL_GLOBAL_SEED",
            "PL_SEED_WORKERS",
        )
        for name in envs:
            os.environ.pop(name, None)

    ########################################################
    #################### TEST / INFERENCE ##################
    ########################################################
    if "test" in str(cfg.meta.task):
        if _is_rank0():
            logger.info(f"PROCEEDING WITH INFERENCE ON TEST SET {cfg.meta.chkpt_local_path_name}")

        # Only initialize W&B on rank0
        if not exists(wandb_logger) and _is_rank0():
            wandb.init(
                project="BMVC-2024",
                name=run_id,
                group="INFERENCE-METRICS",
                job_type=str(cfg.meta.task),
                config=wconf,
                reinit=True,
            )

            wandb_logger = WandbLogger(
                log_model=False,
                project="BMVC-2024",
                name=run_id,
                group="INFERENCE-METRICS",
                job_type=str(cfg.meta.task),
                config=wconf,
                reinit=True,
            )

        if _is_rank0():
            logger.info(f"INFERENCE TYPE: {cfg.meta.inf_type}")

        # Build test dataloader
        _, _, test_dataset = common.dataset_loader(cfg, module_root_path=root_path)
        test_loader = DataLoader(
            test_dataset,
            batch_size=int(cfg.meta.valid_batch_size),
            collate_fn=collate_fn,
            shuffle=False,
            drop_last=False,
            pin_memory=True,
            num_workers=int(cfg.meta.num_workers),
        )

        # Determine how many batches to run
        inf_batches = int(cfg.meta.max_num_inf_samples) if cfg.meta.max_num_inf_samples else len(test_loader)

        # Simple output filenames
        predictions_save_path = os.path.join(outckpt_dir, f"pred_{inf_batches}_{cfg.meta.inf_type}_s{cfg.meta.seed}.pkl")
        metrics_csv_path = os.path.join(outckpt_dir, f"metrics_{inf_batches}_{cfg.meta.inf_type}_s{cfg.meta.seed}.csv")

        prediction_writer = AggregatedPredictionWriterCallback(save_path=predictions_save_path)

        # Initialize trainer for prediction
        trainer = Trainer(
            devices=int(cfg.meta.num_gpus),
            logger=wandb_logger if _is_rank0() else None,
            precision=cfg.meta.precision,
            limit_predict_batches=inf_batches,
            callbacks=[prediction_writer],
        )

        # Ensure model weights are loaded for test/inference
        # If you trained in the same run, plyformer already has weights.
        # Otherwise, load from checkpoint specified in config.
        if "train" not in str(cfg.meta.task):
            if _is_rank0():
                logger.info("Loading model from checkpoint for test/inference...")
            plyformer, model_config = load_model_from_chkpt(
                out_ckpt_dir="./ckpts/",
                model_id=cfg.meta.chkpt_local_path_name,
                use_latest=bool(cfg.meta.chkpt_use_latest),
                cfg=cfg if bool(cfg.meta.use_untrained_config) else None,
            )
            cfg.model = model_config.model
            plyformer.greedy = cfg.meta.inf_type

        single_batch = next(iter(test_loader))

        if _is_rank0():
            logger.info(f"Computing inference for {inf_batches} batches")

        t0 = time.time()

        # Run inference; results are aggregated by callback to predictions_save_path
        preds_list = trainer.predict(model=plyformer, dataloaders=test_loader)

        if _is_rank0():
            logger.info(f"Inference completed in {time.time() - t0:.2f} seconds")
            logger.info(f"Predictions saved at: {predictions_save_path}")

        if "inference" in str(cfg.meta.task):
            if _is_rank0():
                logger.info("COMPUTING MAP SCORES")

            preds_array = load_pickle(predictions_save_path)

            metrics_computed = compute_map(
                preds_array,
                image_size=single_batch["image"].shape[-1],
                compute_by_object=True,
                device="cuda" if torch.cuda.is_available() else "cpu",
            )

            metrics_computed["model"] = run_id
            metrics_computed["dataset"] = next(iter(cfg.dataset))
            metrics_computed["inference_type"] = cfg.meta.inf_type
            metrics_computed["time_taken"] = time.time() - t0
            metrics_computed["time_stamp"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            metrics_computed["num_batches"] = len(preds_list)

            if _is_rank0():
                table = wandb.Table(dataframe=metrics_computed)
                wandb.log({"metrics": table})
                metrics_computed.to_csv(metrics_csv_path)
                logger.info(f"Metrics saved at: {metrics_csv_path}")

        if _is_rank0():
            wandb.finish()


if __name__ == "__main__":
    main()
