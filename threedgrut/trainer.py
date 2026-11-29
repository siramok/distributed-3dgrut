# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import torch
import torch.utils.data
from addict import Dict
from omegaconf import DictConfig, OmegaConf
from torchmetrics import PeakSignalNoiseRatio
from torchmetrics.image import StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

import threedgrut.datasets as datasets
from threedgrut.datasets.protocols import BoundedMultiViewDataset
from threedgrut.datasets.utils import DEFAULT_DEVICE, MultiEpochsDataLoader
from threedgrut.export.ingp_exporter import INGPExporter
from threedgrut.export.ply_exporter import PLYExporter
from threedgrut.export.usdz_exporter import USDZExporter
from threedgrut.model.losses import ssim
from threedgrut.model.model import MixtureOfGaussians
from threedgrut.optimizers import SelectiveAdam
from threedgrut.render import Renderer
from threedgrut.strategy.base import BaseStrategy
from threedgrut.utils.gui import GUI
from threedgrut.utils.logger import logger
from threedgrut.utils.misc import check_step_condition, create_summary_writer, jet_map
from threedgrut.utils.timer import CudaTimer


class Trainer3DGRUT:
    """Trainer for paper: "3D Gaussian Ray Tracing: Fast Tracing of Particle Scenes" """

    model: MixtureOfGaussians
    """ Gaussian Model """

    train_dataset: BoundedMultiViewDataset
    val_dataset: BoundedMultiViewDataset

    train_dataloader: torch.utils.data.DataLoader
    val_dataloader: torch.utils.data.DataLoader

    scene_extent: float = 1.0
    """TODO: Add docstring"""

    scene_bbox: tuple[torch.Tensor, torch.Tensor]  # Tuple of vec3 (min,max)
    """TODO: Add docstring"""

    strategy: BaseStrategy
    """ Strategy for optimizing the Gaussian model in terms of densification, pruning, etc. """

    gui = None
    """ If GUI is enabled, references the GUI interface """

    criterions: Dict
    """ Contains functors required to compute evaluation metrics, i.e. psnr, ssim, lpips """

    tracking: Dict
    """ Contains all components used to report progress of training """

    @staticmethod
    def create_from_checkpoint(resume: str, conf: DictConfig):
        """Create a new trainer from a checkpoint file"""

        conf.resume = resume
        conf.import_ingp.enabled = False
        conf.import_ply.enabled = False
        return Trainer3DGRUT(conf)

    @staticmethod
    def create_from_ingp(ply_path: str, conf: DictConfig):
        """Create a new trainer from an INGP file"""

        conf.resume = ""
        conf.import_ingp.enabled = True
        conf.import_ingp.path = ply_path
        conf.import_ply.enabled = False
        return Trainer3DGRUT(conf)

    @staticmethod
    def create_from_ply(ply_path: str, conf: DictConfig):
        """Create a new trainer from a PLY file"""

        conf.resume = ""
        conf.import_ingp.enabled = False
        conf.import_ply.enabled = True
        conf.import_ply.path = ply_path
        return Trainer3DGRUT(conf)

    @torch.cuda.nvtx.range("setup-trainer")
    def __init__(self, conf: DictConfig, device=None):
        """Set up a new training session, or continue an existing one based on configuration"""

        # Keep track of useful fields
        self.conf = conf
        """ Global configuration of model, scene, optimization, etc"""
        self.device = device if device is not None else DEFAULT_DEVICE
        """ Device used for training and visualizations """
        self.global_step = 0
        """ Current global iteration of the trainer """
        self.n_iterations = conf.n_iterations
        """ Total number of train iterations to take (for multiple passes over the dataset) """
        self.n_epochs = 0
        """ Total number of train epochs / passes, e.g. single pass over the dataset."""
        self.val_frequency = conf.val_frequency
        """ Validation frequency, in terms on global steps """

        # Setup the trainer and components
        logger.log_rule("Load Datasets")
        self.init_dataloaders(conf)
        self.init_scene_extents(self.train_dataset)
        logger.log_rule("Initialize Model")
        self.init_model(conf, self.scene_extent)
        self.init_densification_and_pruning_strategy(conf)
        logger.log_rule("Setup Model Weights & Training")
        self.init_metrics()
        self.setup_training(conf, self.model, self.train_dataset)
        self.init_experiments_tracking(conf)
        self.init_densification_tracking()
        self.init_interval_checkpointing(conf)
        self.init_early_stopping(conf)
        self.init_gui(conf, self.model, self.train_dataset, self.val_dataset, self.scene_bbox)

    def init_dataloaders(self, conf: DictConfig):
        from threedgrut.datasets.utils import configure_dataloader_for_platform

        train_dataset, val_dataset = datasets.make(name=conf.dataset.type, config=conf, ray_jitter=None)
        train_dataloader_kwargs = configure_dataloader_for_platform(
            {
                "num_workers": conf.num_workers,
                "batch_size": 1,
                "shuffle": True,
                "pin_memory": True,
                "persistent_workers": True if conf.num_workers > 0 else False,
            }
        )

        val_dataloader_kwargs = configure_dataloader_for_platform(
            {
                "num_workers": conf.num_workers,
                "batch_size": 1,
                "shuffle": False,
                "pin_memory": True,
                "persistent_workers": True if conf.num_workers > 0 else False,
            }
        )

        train_dataloader = MultiEpochsDataLoader(train_dataset, **train_dataloader_kwargs)
        val_dataloader = torch.utils.data.DataLoader(val_dataset, **val_dataloader_kwargs)

        self.train_dataset = train_dataset
        self.train_dataloader = train_dataloader
        self.val_dataset = val_dataset
        self.val_dataloader = val_dataloader

    def teardown_dataloaders(self):
        if self.train_dataloader is not None:
            del self.train_dataloader
        if self.val_dataloader is not None:
            del self.val_dataloader
        if self.train_dataset is not None:
            del self.train_dataset
        if self.val_dataset is not None:
            del self.val_dataset

    def init_scene_extents(self, train_dataset: BoundedMultiViewDataset) -> None:
        scene_bbox: tuple[torch.Tensor, torch.Tensor]  # Tuple of vec3 (min,max)
        scene_extent = train_dataset.get_scene_extent()
        scene_bbox = train_dataset.get_scene_bbox()
        self.scene_extent = scene_extent
        self.scene_bbox = scene_bbox

    def init_model(self, conf: DictConfig, scene_extent=None) -> None:
        """Initializes the gaussian model and the optix context"""
        self.model = MixtureOfGaussians(conf, scene_extent=scene_extent)

    def init_densification_and_pruning_strategy(self, conf: DictConfig) -> None:
        """Set pre-train / post-train iteration logic. i.e. densification and pruning"""
        assert self.model is not None
        match self.conf.strategy.method:
            case "GSStrategy":
                from threedgrut.strategy.gs import GSStrategy

                self.strategy = GSStrategy(conf, self.model)
                logger.info("🔆 Using GS strategy")
            case "MCMCStrategy":
                from threedgrut.strategy.mcmc import MCMCStrategy

                self.strategy = MCMCStrategy(conf, self.model)
                logger.info("🔆 Using MCMC strategy")
            case _:
                raise ValueError(f"unrecognized model.strategy {conf.strategy.method}")

    def setup_training(self, conf: DictConfig, model: MixtureOfGaussians, train_dataset: BoundedMultiViewDataset):
        """
        Performs required steps to setup the optimization:
        1. Initialize the gaussian model fields: load previous weights from checkpoint, or initialize from scratch.
        2. Build BVH acceleration structure for gaussian model, if not loaded with checkpoint
        3. Set up the optimizer to optimize the gaussian model params
        4. Initialize the densification buffers in the densificaiton strategy
        """

        # Initialize
        if conf.resume:  # Load a checkpoint
            logger.info(f"🤸 Loading a pretrained checkpoint from {conf.resume}!")
            checkpoint = torch.load(conf.resume, weights_only=False)
            model.init_from_checkpoint(checkpoint)
            self.strategy.init_densification_buffer(checkpoint)
            global_step = checkpoint["global_step"]
        elif conf.import_ingp.enabled:
            ingp_path = (
                conf.import_ingp.path
                if conf.import_ingp.path
                else f"{conf.out_dir}/{conf.experiment_name}/export_last.inpg"
            )
            logger.info(f"Loading a pretrained ingp model from {ingp_path}!")
            model.init_from_ingp(ingp_path)
            self.strategy.init_densification_buffer()
            model.build_acc()
            global_step = conf.import_ingp.init_global_step
        elif conf.import_ply.enabled:
            ply_path = (
                conf.import_ply.path
                if conf.import_ply.path
                else f"{conf.out_dir}/{conf.experiment_name}/export_last.ply"
            )
            logger.info(f"Loading a ply model from {ply_path}!")
            model.init_from_ply(ply_path)
            self.strategy.init_densification_buffer()
            model.build_acc()
            global_step = conf.import_ply.init_global_step
        else:
            logger.info(f"🤸 Initiating new 3dgrut training..")
            match conf.initialization.method:
                case "random":
                    model.init_from_random_point_cloud(
                        num_gaussians=conf.initialization.num_gaussians,
                        xyz_max=conf.initialization.xyz_max,
                        xyz_min=conf.initialization.xyz_min,
                    )
                case "colmap":
                    observer_points = torch.tensor(
                        train_dataset.get_observer_points(), dtype=torch.float32, device=self.device
                    )
                    model.init_from_colmap(conf.path, observer_points)
                case "fused_point_cloud":
                    observer_points = torch.tensor(
                        train_dataset.get_observer_points(), dtype=torch.float32, device=self.device
                    )
                    # PLY path: init_ply (relative to the dataset dir) > initialization.fused_point_cloud_path
                    # (upstream behavior, e.g. cusfm configs) > <path>/input.ply
                    fused_pc_path = OmegaConf.select(
                        conf, "initialization.fused_point_cloud_path", default=None, throw_on_missing=False
                    )
                    if conf.get("init_ply"):
                        ply_path = os.path.join(conf.path, conf.init_ply)
                    elif fused_pc_path:
                        ply_path = fused_pc_path
                    else:
                        ply_path = os.path.join(conf.path, "input.ply")
                    logger.info(f"Initializing from accumulated point cloud: {ply_path}")
                    max_points = getattr(conf.initialization, "num_gaussians", 0) or 0
                    model.init_from_fused_point_cloud(ply_path, observer_points, max_points=max_points)
                case "point_cloud":
                    try:
                        ply_path = os.path.join(conf.path, "point_cloud.ply")
                        model.init_from_pretrained_point_cloud(ply_path)
                    except FileNotFoundError as e:
                        logger.error(e)
                        raise e
                case "checkpoint":
                    checkpoint = torch.load(conf.initialization.path)
                    model.init_from_checkpoint(checkpoint, setup_optimizer=False)
                case _:
                    raise ValueError(
                        f"unrecognized initialization.method {conf.initialization.method}, choose from [colmap, point_cloud, random, checkpoint]"
                    )

            self.strategy.init_densification_buffer()

            model.build_acc()
            model.setup_optimizer()
            global_step = 0

        self.global_step = global_step
        self.n_epochs = int((conf.n_iterations + len(train_dataset) - 1) / len(train_dataset))

    def init_gui(
        self,
        conf: DictConfig,
        model: MixtureOfGaussians,
        train_dataset: BoundedMultiViewDataset,
        val_dataset: BoundedMultiViewDataset,
        scene_bbox,
    ):
        gui = None
        if conf.with_gui:
            gui = GUI(conf, model, train_dataset, val_dataset, scene_bbox)
        self.gui = gui

    def init_metrics(self):
        self.criterions = Dict(
            psnr=PeakSignalNoiseRatio(data_range=1).to(self.device),
            ssim=StructuralSimilarityIndexMeasure(data_range=1.0).to(self.device),
            lpips=LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=True).to(self.device),
        )

    def init_experiments_tracking(self, conf: DictConfig):
        # Initialize the tensorboard writer
        object_name = getattr(conf, "object_name_override", "") or Path(conf.path).stem
        writer, out_dir, run_name = create_summary_writer(
            conf, object_name, conf.out_dir, conf.experiment_name, conf.use_wandb
        )
        logger.info(f"📊 Training logs & will be saved to: {out_dir}")

        # Store parsed config for reference
        with open(os.path.join(out_dir, "parsed.yaml"), "w") as fp:
            OmegaConf.save(config=conf, f=fp)

        # Pack all components used to track progress of training
        self.tracking = Dict(writer=writer, run_name=run_name, object_name=object_name, output_dir=out_dir)

    # =============================================================================
    # Interval Checkpointing (lightweight checkpoints for post-processing)
    # =============================================================================
    def init_interval_checkpointing(self, conf: DictConfig) -> None:
        """Initialize interval checkpoint saving for post-hoc metric computation.

        This saves lightweight checkpoints (model params only, no optimizer state)
        at regular intervals along with wall-clock timestamps. These can be used
        by post-processing scripts to compute composited PSNR without slowing
        down training. Load them with `init_from_checkpoint(..., setup_optimizer=False)`.

        Config options (under `interval_checkpoint`):
          - enabled: Whether to save interval checkpoints (default: False)
          - frequency: Save checkpoint every N iterations (default: 1000)
          - save_optimizer: Also store optimizer state and strategy buffers, making the
            checkpoint resumable like ckpt_last.pt (default: False, smaller and faster)
        """
        ic_conf = getattr(conf, "interval_checkpoint", None)

        enabled = bool(getattr(ic_conf, "enabled", False)) if ic_conf is not None else False
        frequency = int(getattr(ic_conf, "frequency", 1000)) if ic_conf is not None else 1000
        save_optimizer = bool(getattr(ic_conf, "save_optimizer", False)) if ic_conf is not None else False

        self._interval_checkpoint = Dict(
            enabled=enabled,
            frequency=frequency,
            save_optimizer=save_optimizer,
            # Track training start time for wall-clock measurements
            training_start_time=None,  # Set when training actually starts
            # File handle for timing log (opened lazily)
            timing_log_file=None,
        )

    def _start_interval_checkpoint_timer(self) -> None:
        """Mark the start of training for wall-clock measurements.

        Called at the beginning of run_training() to establish t=0.
        """
        ic = getattr(self, "_interval_checkpoint", None)
        if ic is not None and ic.enabled:
            ic.training_start_time = time.perf_counter()

    def save_interval_checkpoint(self) -> None:
        """Save a lightweight checkpoint with wall-clock timestamp.

        Saves to: {out_dir}/interval_checkpoints/ckpt_{step}.pt
        Also appends to: {out_dir}/interval_checkpoints/timing.jsonl
        """
        ic = getattr(self, "_interval_checkpoint", None)
        if ic is None or not ic.enabled:
            return

        # Check frequency
        if self.global_step == 0 or self.global_step % ic.frequency != 0:
            return

        out_dir = self.tracking.output_dir
        ckpt_dir = os.path.join(out_dir, "interval_checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)

        # Compute wall-clock time since training started
        if ic.training_start_time is None:
            wall_time = 0.0
        else:
            wall_time = time.perf_counter() - ic.training_start_time

        # Save checkpoint (lightweight: no optimizer state by default)
        parameters = self.model.get_model_parameters()
        parameters |= {"global_step": self.global_step, "epoch": self.n_epochs - 1}
        parameters |= {"wall_time_sec": wall_time}  # Include wall time in checkpoint

        if ic.save_optimizer:
            parameters |= self.strategy.get_strategy_parameters()
        else:
            del parameters["optimizer"]

        ckpt_path = os.path.join(ckpt_dir, f"ckpt_{self.global_step}.pt")
        torch.save(parameters, ckpt_path)

        # Append timing info to JSONL log
        timing_path = os.path.join(ckpt_dir, "timing.jsonl")
        timing_record = {
            "step": self.global_step,
            "wall_time_sec": wall_time,
            "num_gaussians": self.model.num_gaussians,
        }
        with open(timing_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(timing_record) + "\n")

        logger.info(f"💾 Interval checkpoint saved: step={self.global_step}, wall_time={wall_time:.2f}s")

    # =============================================================================
    # Densification/Training Speed Tracking
    # =============================================================================
    def init_densification_tracking(self) -> None:
        """Initialize state for tracking densification events and training speed.

        This enables logging to:
          - training_speed.jsonl: Aggregated stats logged at each validation checkpoint
          - densification_events.jsonl: Individual densification/prune events
        """
        self._densification_tracking = Dict(
            # Track events since last validation for training_speed.jsonl
            last_validation_step=0,
            last_validation_time=None,  # Will be set to time.perf_counter() at validation
            num_gaussians_at_last_validation=None,  # Set at first validation
            num_densify_events=0,
            num_prune_events=0,
            total_gaussian_delta=0,
            # File handles (opened lazily)
            training_speed_file=None,
            densification_events_file=None,
        )

    def _ensure_densification_files_open(self) -> None:
        """Lazily open the JSONL files for densification logging."""
        tracking = getattr(self, "_densification_tracking", None)
        if tracking is None:
            return

        out_dir = self.tracking.output_dir

        if tracking.training_speed_file is None:
            training_speed_path = os.path.join(out_dir, "training_speed.jsonl")
            tracking.training_speed_file = open(training_speed_path, "a", encoding="utf-8")

        if tracking.densification_events_file is None:
            densification_events_path = os.path.join(out_dir, "densification_events.jsonl")
            tracking.densification_events_file = open(densification_events_path, "a", encoding="utf-8")

    def _close_densification_files(self) -> None:
        """Close the JSONL files for densification logging."""
        tracking = getattr(self, "_densification_tracking", None)
        if tracking is None:
            return

        if tracking.training_speed_file is not None:
            tracking.training_speed_file.close()
            tracking.training_speed_file = None

        if tracking.densification_events_file is not None:
            tracking.densification_events_file.close()
            tracking.densification_events_file = None

    def log_densification_event(
        self,
        step: int,
        event_type: str,
        num_gaussians_before: int,
        num_gaussians_after: int,
    ) -> None:
        """Log a single densification or pruning event.

        Args:
            step: Current training step
            event_type: "densify" or "prune"
            num_gaussians_before: Gaussian count before the operation
            num_gaussians_after: Gaussian count after the operation
        """
        tracking = getattr(self, "_densification_tracking", None)
        if tracking is None:
            return

        self._ensure_densification_files_open()

        gaussian_delta = num_gaussians_after - num_gaussians_before

        # Update tracking counters
        if event_type == "densify":
            tracking.num_densify_events += 1
        elif event_type == "prune":
            tracking.num_prune_events += 1
        tracking.total_gaussian_delta += gaussian_delta

        # Write to densification_events.jsonl
        event_record = {
            "step": step,
            "event_type": event_type,
            "num_gaussians_before": num_gaussians_before,
            "num_gaussians_after": num_gaussians_after,
            "gaussian_delta": gaussian_delta,
        }

        if tracking.densification_events_file is not None:
            tracking.densification_events_file.write(json.dumps(event_record) + "\n")
            tracking.densification_events_file.flush()

    def log_training_speed(self) -> None:
        """Log training speed stats at validation time.

        Writes to training_speed.jsonl with aggregated stats since last validation.
        Should be called at the end of run_validation_pass().
        """
        tracking = getattr(self, "_densification_tracking", None)
        if tracking is None:
            return

        self._ensure_densification_files_open()

        current_step = self.global_step
        current_time = time.perf_counter()
        current_num_gaussians = self.model.num_gaussians

        # Initialize on first call
        if tracking.last_validation_time is None:
            tracking.last_validation_time = current_time
            tracking.last_validation_step = current_step
            tracking.num_gaussians_at_last_validation = current_num_gaussians
            return  # Skip first validation (no interval to measure)

        # Compute stats for this interval
        steps_in_interval = current_step - tracking.last_validation_step
        time_in_interval = current_time - tracking.last_validation_time

        if time_in_interval > 0 and steps_in_interval > 0:
            iter_per_sec = steps_in_interval / time_in_interval
        else:
            iter_per_sec = 0.0

        gaussians_start = tracking.num_gaussians_at_last_validation or current_num_gaussians

        # Write to training_speed.jsonl
        speed_record = {
            "validation_step": current_step,
            "steps_in_interval": steps_in_interval,
            "time_in_interval_sec": time_in_interval,
            "iter_per_sec": iter_per_sec,
            "num_gaussians_start": gaussians_start,
            "num_gaussians_end": current_num_gaussians,
            "num_densify_events": tracking.num_densify_events,
            "num_prune_events": tracking.num_prune_events,
            "total_gaussian_delta": tracking.total_gaussian_delta,
        }

        if tracking.training_speed_file is not None:
            tracking.training_speed_file.write(json.dumps(speed_record) + "\n")
            tracking.training_speed_file.flush()

        # Reset counters for next interval
        tracking.last_validation_step = current_step
        tracking.last_validation_time = current_time
        tracking.num_gaussians_at_last_validation = current_num_gaussians
        tracking.num_densify_events = 0
        tracking.num_prune_events = 0
        tracking.total_gaussian_delta = 0

    # =============================================================================
    # Early stopping on a validation-PSNR target (per process, no MPI coordination)
    # =============================================================================
    def init_early_stopping(self, conf: DictConfig) -> None:
        """Set up PSNR-target early stopping (config block `early_stopping`).

        When enabled, every `check_every` iterations the model renders up to `max_val_views`
        evenly spaced views of this run's validation split; training stops once their mean
        PSNR (computed like the validation metric) reaches `target_psnr`.
        """
        es_conf = conf.get("early_stopping", None) or {}
        enabled = bool(es_conf.get("enabled", False))
        check_every = int(es_conf.get("check_every", 1000))
        max_val_views = int(es_conf.get("max_val_views", 8))

        val_indices = []
        num_val = len(self.val_dataset) if self.val_dataset is not None else 0
        if enabled and num_val > 0 and max_val_views > 0:
            num_views = min(max_val_views, num_val)
            val_indices = sorted({int(i) for i in np.linspace(0, num_val - 1, num_views).round()})
        if enabled and (check_every <= 0 or not val_indices):
            logger.warning(
                f"Early stopping disabled: check_every={check_every}, {num_val} validation views, "
                f"max_val_views={max_val_views}"
            )
            enabled = False

        self.early_stopping = Dict(
            enabled=enabled,
            target_psnr=float(es_conf.get("target_psnr", 35.0)),
            check_every=check_every,
            val_indices=val_indices,
            should_stop=False,
        )
        self._training_start_time = None

    @torch.no_grad()
    def _early_stopping_val_psnr(self) -> float:
        """Mean PSNR over the early-stopping validation views (same metric as the validation pass)."""
        psnr = self.criterions["psnr"]
        was_training = self.model.training
        self.model.eval()
        try:
            values = []
            for idx in self.early_stopping.val_indices:
                # Same batching as the (batch_size=1) validation DataLoader, without creating one.
                batch = torch.utils.data.default_collate([self.val_dataset[idx]])
                gpu_batch = self.val_dataset.get_gpu_batch_with_intrinsics(batch)
                outputs = self.model(gpu_batch, train=False)
                values.append(psnr(outputs["pred_rgb"], gpu_batch.rgb_gt).item())
        finally:
            self.model.train(was_training)
        return float(np.mean(values))

    def check_early_stopping(self) -> bool:
        """Run the PSNR check if one is due at the current global step; return True to stop training."""
        es = self.early_stopping
        step = self.global_step
        if not es.enabled or es.should_stop or step == 0 or step % es.check_every != 0:
            return es.should_stop
        if step >= self.conf.n_iterations:
            return False  # training ends here anyway

        val_psnr = self._early_stopping_val_psnr()
        logger.info(
            f"Early stopping check at iteration {step}: val PSNR {val_psnr:.3f} dB over "
            f"{len(es.val_indices)} views (target {es.target_psnr:.3f} dB)"
        )
        if self.conf.enable_writer:
            self.tracking.writer.add_scalar("early_stopping/val_psnr", val_psnr, step)
        if val_psnr < es.target_psnr:
            return False

        es.should_stop = True
        elapsed = time.perf_counter() - self._training_start_time if self._training_start_time is not None else 0.0
        record = {
            "event": "early_stop",
            "iteration": step,
            "val_psnr": val_psnr,
            "target_psnr": es.target_psnr,
            "elapsed_sec": elapsed,
        }
        with open(os.path.join(self.tracking.output_dir, "timing.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        logger.info(f"Early stopping at iteration {step}: val PSNR {val_psnr:.3f} dB >= {es.target_psnr:.3f} dB")
        return True

    @torch.cuda.nvtx.range("get_metrics")
    def get_metrics(
        self,
        gpu_batch: dict[str, torch.Tensor],
        outputs: dict[str, torch.Tensor],
        losses: dict[str, torch.Tensor],
        profilers: dict[str, CudaTimer],
        split: str = "training",
        iteration: Optional[int] = None,
    ) -> dict[str, Union[int, float]]:
        """Computes dictionary of single batch metrics based on current batch output.
        Args:
            gpu_batch: GT data of current batch
            output: model prediction for current batch
            losses: dictionary of loss terms computed for current batch
            split: name of split metrics are computed for - 'training' or 'validation'
            iteration: optional, local iteration number within the current pass, e.g 0 <= iter < len(dataset).
        Returns:
            Dictionary of metrics
        """
        metrics = dict()
        step = self.global_step

        rgb_gt = gpu_batch.rgb_gt
        rgb_pred = outputs["pred_rgb"]

        psnr = self.criterions["psnr"]
        ssim = self.criterions["ssim"]
        lpips = self.criterions["lpips"]

        # Move losses to cpu once
        metrics["losses"] = {k: v.detach().item() for k, v in losses.items()}

        is_compute_train_hit_metrics = (split == "training") and (step % self.conf.writer.hit_stat_frequency == 0)
        is_compute_validation_metrics = split == "validation"

        if is_compute_train_hit_metrics or is_compute_validation_metrics:
            metrics["hits_mean"] = outputs["hits_count"].mean().item()
            metrics["hits_std"] = outputs["hits_count"].std().item()
            metrics["hits_min"] = outputs["hits_count"].min().item()
            metrics["hits_max"] = outputs["hits_count"].max().item()

        if is_compute_validation_metrics:
            with torch.cuda.nvtx.range(f"criterions_psnr"):
                metrics["psnr"] = psnr(rgb_pred, rgb_gt).item()

            rgb_gt_full = rgb_gt.permute(0, 3, 1, 2)
            pred_rgb_full = rgb_pred.permute(0, 3, 1, 2)
            pred_rgb_full_clipped = rgb_pred.clip(0, 1).permute(0, 3, 1, 2)

            with torch.cuda.nvtx.range(f"criterions_ssim"):
                metrics["ssim"] = ssim(pred_rgb_full, rgb_gt_full).item()
            with torch.cuda.nvtx.range(f"criterions_lpips"):
                metrics["lpips"] = lpips(pred_rgb_full_clipped, rgb_gt_full).item()

            if iteration in self.conf.writer.log_image_views:
                metrics["img_hit_counts"] = jet_map(outputs["hits_count"][-1], self.conf.writer.max_num_hits)
                metrics["img_gt"] = gpu_batch.rgb_gt[-1].clip(0, 1.0)
                metrics["img_pred"] = outputs["pred_rgb"][-1].clip(0, 1.0)
                metrics["img_pred_dist"] = jet_map(outputs["pred_dist"][-1], 100)
                metrics["img_pred_opacity"] = jet_map(outputs["pred_opacity"][-1], 1)

        if profilers:
            timings = {}
            for key, timer in profilers.items():
                if timer.enabled:
                    timings[key] = timer.timing()
            if timings:
                metrics["timings"] = timings

        return metrics

    @torch.cuda.nvtx.range("get_losses")
    def get_losses(
        self, gpu_batch: dict[str, torch.Tensor], outputs: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Computes dictionary of losses for current batch.
        Args:
            gpu_batch: GT data of current batch
            outputs: model prediction for current batch
        Returns:
            losses: dictionary of loss terms computed for current batch.
        """
        rgb_gt = gpu_batch.rgb_gt
        rgb_pred = outputs["pred_rgb"]
        mask = gpu_batch.mask

        # Mask out the invalid pixels if the mask is provided
        if mask is not None:
            rgb_gt = rgb_gt * mask
            rgb_pred = rgb_pred * mask

        # L1 loss
        loss_l1 = torch.zeros(1, device=self.device)
        lambda_l1 = 0.0
        if self.conf.loss.use_l1:
            with torch.cuda.nvtx.range(f"loss-l1"):
                loss_l1 = torch.abs(rgb_pred - rgb_gt).mean()
                lambda_l1 = self.conf.loss.lambda_l1

        # L2 loss
        loss_l2 = torch.zeros(1, device=self.device)
        lambda_l2 = 0.0
        if self.conf.loss.use_l2:
            with torch.cuda.nvtx.range(f"loss-l2"):
                loss_l2 = torch.nn.functional.mse_loss(outputs["pred_rgb"], rgb_gt)
                lambda_l2 = self.conf.loss.lambda_l2

        # DSSIM loss
        loss_ssim = torch.zeros(1, device=self.device)
        lambda_ssim = 0.0
        if self.conf.loss.use_ssim:
            with torch.cuda.nvtx.range(f"loss-ssim"):
                rgb_gt_full = torch.permute(rgb_gt, (0, 3, 1, 2))
                pred_rgb_full = torch.permute(rgb_pred, (0, 3, 1, 2))
                loss_ssim = 1.0 - ssim(pred_rgb_full, rgb_gt_full)
                lambda_ssim = self.conf.loss.lambda_ssim

        # Opacity regularization
        loss_opacity = torch.zeros(1, device=self.device)
        lambda_opacity = 0.0
        if self.conf.loss.use_opacity:
            with torch.cuda.nvtx.range(f"loss-opacity"):
                loss_opacity = torch.abs(self.model.get_density()).mean()
                lambda_opacity = self.conf.loss.lambda_opacity

        # Scale regularization
        loss_scale = torch.zeros(1, device=self.device)
        lambda_scale = 0.0
        if self.conf.loss.use_scale:
            with torch.cuda.nvtx.range(f"loss-scale"):
                loss_scale = torch.abs(self.model.get_scale()).mean()
                lambda_scale = self.conf.loss.lambda_scale

        # Total loss
        loss = lambda_l1 * loss_l1 + lambda_ssim * loss_ssim + lambda_opacity * loss_opacity + lambda_scale * loss_scale
        return dict(
            total_loss=loss,
            l1_loss=lambda_l1 * loss_l1,
            l2_loss=lambda_l2 * loss_l2,
            ssim_loss=lambda_ssim * loss_ssim,
            opacity_loss=lambda_opacity * loss_opacity,
            scale_loss=lambda_scale * loss_scale,
        )

    @torch.cuda.nvtx.range("log_validation_iter")
    def log_validation_iter(
        self,
        gpu_batch: dict[str, torch.Tensor],
        outputs: dict[str, torch.Tensor],
        batch_metrics: dict[str, Any],
        iteration: Optional[int] = None,
    ) -> None:
        """Log information after a single validation iteration.
        Args:
            gpu_batch: GT data of current batch
            outputs: model prediction for current batch
            batch_metrics: dictionary of metrics computed for current batch
            iteration: optional, local iteration number within the current pass, e.g 0 <= iter < len(dataset).
        """
        logger.log_progress(
            task_name="Validation",
            advance=1,
            iteration=f"{str(iteration)}",
            psnr=batch_metrics["psnr"],
            loss=batch_metrics["losses"]["total_loss"],
        )

    @torch.cuda.nvtx.range("log_validation_pass")
    def log_validation_pass(self, metrics: dict[str, Any]) -> None:
        """Log information after a single validation pass.
        Args:
            metrics: dictionary of aggregated metrics for all batches in current pass.
        """
        writer = self.tracking.writer
        global_step = self.global_step

        if "img_pred" in metrics:
            writer.add_images("image/pred/val", torch.stack(metrics["img_pred"]), global_step, dataformats="NHWC")
        if "img_gt" in metrics:
            writer.add_images("image/gt", torch.stack(metrics["img_gt"]), global_step, dataformats="NHWC")
        if "img_hit_counts" in metrics:
            writer.add_images(
                "image/hit_counts/val", torch.stack(metrics["img_hit_counts"]), global_step, dataformats="NHWC"
            )
        if "img_pred_dist" in metrics:
            writer.add_images("image/dist/val", torch.stack(metrics["img_pred_dist"]), global_step, dataformats="NHWC")
        if "img_pred_opacity" in metrics:
            writer.add_images(
                "image/opacity/val", torch.stack(metrics["img_pred_opacity"]), global_step, dataformats="NHWC"
            )

        mean_timings = {}
        if "timings" in metrics:
            for time_key in metrics["timings"]:
                mean_timings[time_key] = np.mean(metrics["timings"][time_key])
                writer.add_scalar("time/" + time_key + "/val", mean_timings[time_key], global_step)

        writer.add_scalar("num_particles/val", self.model.num_gaussians, self.global_step)

        mean_psnr = np.mean(metrics["psnr"])
        writer.add_scalar("psnr/val", mean_psnr, global_step)
        writer.add_scalar("ssim/val", np.mean(metrics["ssim"]), global_step)
        writer.add_scalar("lpips/val", np.mean(metrics["lpips"]), global_step)
        writer.add_scalar("hits/min/val", np.mean(metrics["hits_min"]), global_step)
        writer.add_scalar("hits/max/val", np.mean(metrics["hits_max"]), global_step)
        writer.add_scalar("hits/mean/val", np.mean(metrics["hits_mean"]), global_step)

        loss = np.mean(metrics["losses"]["total_loss"])
        writer.add_scalar("loss/total/val", loss, global_step)
        if self.conf.loss.use_l1:
            l1_loss = np.mean(metrics["losses"]["l1_loss"])
            writer.add_scalar("loss/l1/val", l1_loss, global_step)
        if self.conf.loss.use_l2:
            l2_loss = np.mean(metrics["losses"]["l2_loss"])
            writer.add_scalar("loss/l2/val", l2_loss, global_step)
        if self.conf.loss.use_ssim:
            ssim_loss = np.mean(metrics["losses"]["ssim_loss"])
            writer.add_scalar("loss/ssim/val", ssim_loss, global_step)

        table = {k: np.mean(v) for k, v in metrics.items() if k in ("psnr", "ssim", "lpips")}
        for time_key in mean_timings:
            table[time_key] = f"{'{:.2f}'.format(mean_timings[time_key])}" + " ms/it"
        logger.log_table(f"📊 Validation Metrics - Step {global_step}", record=table)

    @torch.cuda.nvtx.range(f"log_training_iter")
    def log_training_iter(
        self,
        gpu_batch: dict[str, torch.Tensor],
        outputs: dict[str, torch.Tensor],
        batch_metrics: dict[str, Any],
        iteration: Optional[int] = None,
    ) -> None:
        """Log information after a single training iteration.
        Args:
            gpu_batch: GT data of current batch
            outputs: model prediction for current batch
            batch_metrics: dictionary of metrics computed for current batch
            iteration: optional, local iteration number within the current pass, e.g 0 <= iter < len(dataset).
        """
        writer = self.tracking.writer
        global_step = self.global_step

        if self.conf.enable_writer and global_step > 0 and global_step % self.conf.log_frequency == 0:
            loss = np.mean(batch_metrics["losses"]["total_loss"])
            writer.add_scalar("loss/total/train", loss, global_step)
            if self.conf.loss.use_l1:
                l1_loss = np.mean(batch_metrics["losses"]["l1_loss"])
                writer.add_scalar("loss/l1/train", l1_loss, global_step)
            if self.conf.loss.use_l2:
                l2_loss = np.mean(batch_metrics["losses"]["l2_loss"])
                writer.add_scalar("loss/l2/train", l2_loss, global_step)
            if self.conf.loss.use_ssim:
                ssim_loss = np.mean(batch_metrics["losses"]["ssim_loss"])
                writer.add_scalar("loss/ssim/train", ssim_loss, global_step)
            if self.conf.loss.use_opacity:
                opacity_loss = np.mean(batch_metrics["losses"]["opacity_loss"])
                writer.add_scalar("loss/opacity/train", opacity_loss, global_step)
            if self.conf.loss.use_scale:
                scale_loss = np.mean(batch_metrics["losses"]["scale_loss"])
                writer.add_scalar("loss/scale/train", scale_loss, global_step)
            if "psnr" in batch_metrics:
                writer.add_scalar("psnr/train", batch_metrics["psnr"], self.global_step)
            if "ssim" in batch_metrics:
                writer.add_scalar("ssim/train", batch_metrics["ssim"], self.global_step)
            if "lpips" in batch_metrics:
                writer.add_scalar("lpips/train", batch_metrics["lpips"], self.global_step)
            if "hits_mean" in batch_metrics:
                writer.add_scalar("hits/mean/train", batch_metrics["hits_mean"], self.global_step)
            if "hits_std" in batch_metrics:
                writer.add_scalar("hits/std/train", batch_metrics["hits_std"], self.global_step)
            if "hits_min" in batch_metrics:
                writer.add_scalar("hits/min/train", batch_metrics["hits_min"], self.global_step)
            if "hits_max" in batch_metrics:
                writer.add_scalar("hits/max/train", batch_metrics["hits_max"], self.global_step)

            if "timings" in batch_metrics:
                for time_key in batch_metrics["timings"]:
                    writer.add_scalar(
                        "time/" + time_key + "/train", batch_metrics["timings"][time_key], self.global_step
                    )

            writer.add_scalar("num_particles/train", self.model.num_gaussians, self.global_step)
            writer.add_scalar("train/num_GS", self.model.num_gaussians, self.global_step)

            # # NOTE: hack to easily compare with 3DGS
            # writer.add_scalar("train_loss_patches/total_loss", loss, global_step)
            # writer.add_scalar("gaussians/count", self.model.num_gaussians, self.global_step)

        logger.log_progress(
            task_name="Training",
            advance=1,
            step=f"{str(self.global_step)}",
            loss=batch_metrics["losses"]["total_loss"],
        )

    @torch.cuda.nvtx.range(f"log_training_pass")
    def log_training_pass(self, metrics):
        """Log information after a single training pass.
        Args:
            metrics: dictionary of aggregated metrics for all batches in current pass.
        """
        pass

    @torch.cuda.nvtx.range(f"on_training_end")
    def on_training_end(self):
        """Callback that prompts at the end of training."""
        conf = self.conf
        out_dir = self.tracking.output_dir

        # Close densification tracking files
        self._close_densification_files()

        # Export the mixture-of-3d-gaussians in mogt file
        logger.log_rule("Exporting Models")
        if conf.export_ingp.enabled:
            ingp_path = conf.export_ingp.path if conf.export_ingp.path else os.path.join(out_dir, "export_last.ingp")
            exporter = INGPExporter()
            exporter.export(
                self.model,
                Path(ingp_path),
                dataset=self.train_dataset,
                conf=conf,
                force_half=conf.export_ingp.force_half,
            )
        if conf.export_ply.enabled:
            ply_path = conf.export_ply.path if conf.export_ply.path else os.path.join(out_dir, "export_last.ply")
            exporter = PLYExporter()
            exporter.export(self.model, Path(ply_path), dataset=self.train_dataset, conf=conf)
        if conf.export_usdz.enabled:
            usdz_path = conf.export_usdz.path if conf.export_usdz.path else os.path.join(out_dir, "export_last.usdz")
            exporter = USDZExporter()
            exporter.export(self.model, Path(usdz_path), dataset=self.train_dataset, conf=conf)

        # Evaluate on test set
        if conf.test_last:
            logger.log_rule("Evaluation on Test Set")

            self.teardown_dataloaders()
            self.save_checkpoint(last_checkpoint=True)

            # Renderer test split. This always evaluates this process's model on its own test set
            # (no compositing, even under MPI); composited evaluation across domains is done
            # separately by scripts/render_domains.py. `volume_eval` selects the evaluation outputs.
            renderer = Renderer.from_preloaded_model(
                model=self.model,
                out_dir=out_dir,
                path=conf.path,
                save_gt=False,
                writer=self.tracking.writer,
                global_step=self.global_step,
                compute_extra_metrics=conf.compute_extra_metrics,
            )
            renderer.render_local()

    @torch.cuda.nvtx.range(f"save_checkpoint")
    def save_checkpoint(self, last_checkpoint: bool = False):
        """Saves checkpoint to a path under {conf.out_dir}/{conf.experiment_name}.
        Args:
            last_checkpoint: If true, will update checkpoint title to 'last'.
                             Otherwise uses global step
        """
        global_step = self.global_step
        out_dir = self.tracking.output_dir
        parameters = self.model.get_model_parameters()
        parameters |= {"global_step": self.global_step, "epoch": self.n_epochs - 1}

        strategy_parameters = self.strategy.get_strategy_parameters()
        parameters = {**parameters, **strategy_parameters}

        os.makedirs(os.path.join(out_dir, f"ours_{int(global_step)}"), exist_ok=True)
        if not last_checkpoint:
            ckpt_path = os.path.join(out_dir, f"ours_{int(global_step)}", f"ckpt_{global_step}.pt")
        else:
            ckpt_path = os.path.join(out_dir, "ckpt_last.pt")
        torch.save(parameters, ckpt_path)
        logger.info(f'💾 Saved checkpoint to: "{os.path.abspath(ckpt_path)}"')

    def render_gui(self, scene_updated):
        """Render & refresh a single frame for the gui"""
        gui = self.gui
        if gui is not None:
            import polyscope as ps

            if gui.live_update:
                if scene_updated or self.model.positions.requires_grad:
                    gui.update_cloud_viz()
                gui.update_render_view_viz()

            ps.frame_tick()
            while not gui.viz_do_train:
                ps.frame_tick()

            if ps.window_requests_close():
                logger.warning(
                    "Terminating training from GUI window is not supported. Please terminate it from the terminal."
                )

    @torch.cuda.nvtx.range(f"run_train_pass")
    def run_train_pass(self, conf: DictConfig):
        """Runs a single train epoch over the dataset."""
        global_step = self.global_step
        model = self.model

        metrics = []
        profilers = {
            "inference": CudaTimer(enabled=self.conf.enable_frame_timings),
            "backward": CudaTimer(enabled=self.conf.enable_frame_timings),
            "build_as": CudaTimer(enabled=self.conf.enable_frame_timings),
        }

        for iter, batch in enumerate(self.train_dataloader):

            # Check if we have reached the maximum number of iterations
            if self.global_step >= conf.n_iterations:
                return

            # Access the GPU-cache batch data
            gpu_batch = self.train_dataset.get_gpu_batch_with_intrinsics(batch)

            # Perform validation if required
            is_time_to_validate = (global_step > 0 or conf.validate_first) and (global_step % self.val_frequency == 0)
            if is_time_to_validate:
                self.run_validation_pass(conf)

            # Compute the outputs of a single batch
            with torch.cuda.nvtx.range(f"train_{global_step}_fwd"):
                profilers["inference"].start()
                outputs = model(gpu_batch, train=True, frame_id=global_step)
                profilers["inference"].end()

            # Compute the losses of a single batch
            with torch.cuda.nvtx.range(f"train_{global_step}_loss"):
                batch_losses = self.get_losses(gpu_batch, outputs)

            # Backward strategy step
            with torch.cuda.nvtx.range(f"train_{global_step}_pre_bwd"):
                self.strategy.pre_backward(
                    step=global_step,
                    scene_extent=self.scene_extent,
                    train_dataset=self.train_dataset,
                    batch=gpu_batch,
                    writer=self.tracking.writer,
                )

            # Back-propagate the gradients and update the parameters
            with torch.cuda.nvtx.range(f"train_{global_step}_bwd"):
                profilers["backward"].start()
                batch_losses["total_loss"].backward()
                profilers["backward"].end()

            # Post backward strategy step
            with torch.cuda.nvtx.range(f"train_{global_step}_post_bwd"):
                scene_updated = self.strategy.post_backward(
                    step=global_step,
                    scene_extent=self.scene_extent,
                    train_dataset=self.train_dataset,
                    batch=gpu_batch,
                    writer=self.tracking.writer,
                )

            # Optimizer step
            with torch.cuda.nvtx.range(f"train_{global_step}_backprop"):
                if isinstance(model.optimizer, SelectiveAdam):
                    assert (
                        outputs["mog_visibility"].shape == model.density.shape
                    ), f"Visibility shape {outputs['mog_visibility'].shape} does not match density shape {model.density.shape}"
                    model.optimizer.step(outputs["mog_visibility"])
                else:
                    model.optimizer.step()
                model.optimizer.zero_grad()

            # Scheduler step
            with torch.cuda.nvtx.range(f"train_{global_step}_scheduler"):
                model.scheduler_step(global_step)

            # Post optimizer strategy step (densification and pruning)
            # Track Gaussian count before/after to log densification events
            num_gaussians_before = model.num_gaussians
            with torch.cuda.nvtx.range(f"train_{global_step}_post_opt_step"):
                scene_updated_opt = self.strategy.post_optimizer_step(
                    step=global_step,
                    scene_extent=self.scene_extent,
                    train_dataset=self.train_dataset,
                    batch=gpu_batch,
                    writer=self.tracking.writer,
                )
                scene_updated = scene_updated or scene_updated_opt

            # Log densification event if Gaussian count changed
            num_gaussians_after = model.num_gaussians
            if num_gaussians_after != num_gaussians_before:
                event_type = "densify" if num_gaussians_after > num_gaussians_before else "prune"
                self.log_densification_event(
                    step=global_step,
                    event_type=event_type,
                    num_gaussians_before=num_gaussians_before,
                    num_gaussians_after=num_gaussians_after,
                )

            # Update the SH if required
            if self.model.progressive_training and check_step_condition(
                global_step, 0, 1e6, self.model.feature_dim_increase_interval
            ):
                self.model.increase_num_active_features()

            # Update the BVH if required
            if scene_updated or (
                conf.model.bvh_update_frequency > 0 and global_step % conf.model.bvh_update_frequency == 0
            ):
                with torch.cuda.nvtx.range(f"train_{global_step}_bvh"):
                    profilers["build_as"].start()
                    model.build_acc(rebuild=True)
                    profilers["build_as"].end()

            # Increment the global step
            self.global_step += 1
            global_step = self.global_step

            # Compute metrics
            batch_metrics = self.get_metrics(
                gpu_batch, outputs, batch_losses, profilers, split="training", iteration=iter
            )

            if "forward_render" in model.renderer.timings:
                batch_metrics["timings"]["forward_render_cuda"] = model.renderer.timings["forward_render"]
            if "backward_render" in model.renderer.timings:
                batch_metrics["timings"]["backward_render_cuda"] = model.renderer.timings["backward_render"]
            metrics.append(batch_metrics)

            # !!! Below global step has been incremented !!!
            with torch.cuda.nvtx.range(f"train_{global_step-1}_log_iter"):
                self.log_training_iter(gpu_batch, outputs, batch_metrics, iter)

            with torch.cuda.nvtx.range(f"train_{global_step-1}_save_ckpt"):
                if global_step in conf.checkpoint.iterations:
                    self.save_checkpoint()

            # Save interval checkpoint for post-hoc metric computation
            with torch.cuda.nvtx.range(f"train_{global_step-1}_interval_ckpt"):
                self.save_interval_checkpoint()

            with torch.cuda.nvtx.range(f"train_{global_step-1}_update_gui"):
                self.render_gui(scene_updated)  # Updating the GUI

            # Early stopping on validation PSNR (after this step's checkpoints, so the
            # interval checkpoint and timing record of the stopping step are written)
            with torch.cuda.nvtx.range(f"train_{global_step-1}_early_stopping"):
                if self.check_early_stopping():
                    return

        self.log_training_pass(metrics)

    @torch.cuda.nvtx.range(f"run_validation_pass")
    @torch.no_grad()
    def run_validation_pass(self, conf: DictConfig) -> dict[str, Any]:
        """Runs a single validation epoch over the dataset.
        Returns:
             dictionary of metrics computed and aggregated over validation set.
        """

        profilers = {
            "inference": CudaTimer(),
        }
        metrics = []
        logger.info(f"Step {self.global_step} -- Running validation..")
        logger.start_progress(task_name="Validation", total_steps=len(self.val_dataloader), color="medium_purple3")

        for val_iteration, batch_idx in enumerate(self.val_dataloader):

            # Access the GPU-cache batch data
            gpu_batch = self.val_dataset.get_gpu_batch_with_intrinsics(batch_idx)

            # Compute the outputs of a single batch
            with torch.cuda.nvtx.range(f"train.validation_step_{self.global_step}"):
                profilers["inference"].start()
                outputs = self.model(gpu_batch, train=False)
                profilers["inference"].end()
                batch_losses = self.get_losses(gpu_batch, outputs)
                batch_metrics = self.get_metrics(
                    gpu_batch, outputs, batch_losses, profilers, split="validation", iteration=val_iteration
                )

                self.log_validation_iter(gpu_batch, outputs, batch_metrics, iteration=val_iteration)
                metrics.append(batch_metrics)

        logger.end_progress(task_name="Validation")

        metrics = self._flatten_list_of_dicts(metrics)
        self.log_validation_pass(metrics)

        # Log training speed stats (for densification analysis)
        self.log_training_speed()

        return metrics

    @staticmethod
    def _flatten_list_of_dicts(list_of_dicts):
        """
        Converts list of dicts -> dict of lists.
        Supports flattening of up to 2 levels of dict hierarchies
        """
        flat_dict = defaultdict(list)
        for d in list_of_dicts:
            for k, v in d.items():
                if isinstance(v, dict):
                    flat_dict[k] = defaultdict(list) if k not in flat_dict else flat_dict[k]
                    for inner_k, inner_v in v.items():
                        flat_dict[k][inner_k].append(inner_v)
                else:
                    flat_dict[k].append(v)
        return flat_dict

    def run_training(self):
        """Initiate training logic for n_epochs.
        Training and validation are controlled by the config.
        """
        assert self.model.optimizer is not None, "Optimizer needs to be initialized before the training can start!"
        conf = self.conf

        logger.log_rule(f"Training {conf.render.method.upper()}")

        # Start interval checkpoint timer (for wall-clock measurements)
        self._start_interval_checkpoint_timer()
        self._training_start_time = time.perf_counter()

        # Training loop
        logger.start_progress(task_name="Training", total_steps=conf.n_iterations, color="spring_green1")

        for epoch_idx in range(self.n_epochs):
            self.run_train_pass(conf)
            if self.early_stopping.should_stop:
                break

        logger.end_progress(task_name="Training")

        # Report training statistics
        stats = logger.finished_tasks["Training"]
        table = dict(
            n_steps=f"{self.global_step}",
            n_epochs=f"{self.n_epochs}",
            training_time=f"{stats['elapsed']:.2f} s",
            iteration_speed=f"{self.global_step / stats['elapsed']:.2f} it/s",
        )
        logger.log_table(f"🎊 Training Statistics", record=table)

        # Perform testing
        self.on_training_end()
        logger.info(f"🥳 Training Complete.")

        # Updating the GUI
        if self.gui is not None:
            self.gui.training_done = True
            logger.info(f"🎨 GUI Blocking... Terminate GUI to Stop.")
            self.gui.block_in_rendering_loop(fps=60)
