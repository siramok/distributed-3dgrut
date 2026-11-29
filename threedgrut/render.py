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
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torchvision
from omegaconf import OmegaConf
from torchmetrics import PeakSignalNoiseRatio
from torchmetrics.image import StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

import threedgrut.datasets as datasets
from threedgrut.model.model import MixtureOfGaussians
from threedgrut.utils.color_correct import color_correct_affine
from threedgrut.utils.logger import logger
from threedgrut.utils.misc import create_summary_writer
from threedgrut.utils.render import (
    apply_background,
    apply_feature_decoder,
    apply_post_processing,
)


def _apply_eval_overrides(conf) -> None:
    """Render settings used for evaluation (upstream 3DGRUT behavior)."""
    if conf["render"]["method"] == "3dgrt":
        conf["render"]["particle_kernel_density_clamping"] = True
        conf["render"]["min_transmittance"] = 0.03
    conf["render"]["enable_kernel_timings"] = True


def complete_legacy_config(conf):
    """Returns ``conf`` with the config keys that checkpoints of older 3DGRUT versions lack (e.g. those trained
    with upstream 16b7b19, the base of the code used for the paper) filled in from ``configs/base_gs.yaml`` and
    ``configs/render/<method>.yaml``. Keys present in ``conf`` keep their values."""
    configs_dir = Path(__file__).resolve().parents[1] / "configs"

    def load(name):
        cfg = OmegaConf.load(configs_dir / name)
        for key in ("defaults", "hydra"):
            cfg.pop(key, None)
        return cfg

    method = conf["render"]["method"]
    render_defaults = load("render/3dgrt.yaml")
    if method != "3dgrt":
        render_defaults = OmegaConf.merge(render_defaults, load(f"render/{method}.yaml"))
    defaults = OmegaConf.merge(load("base_gs.yaml"), {"render": render_defaults})
    # The feature type moved from model.progressive_training.feature_type to model.feature_type
    legacy_feature_type = OmegaConf.select(conf, "model.progressive_training.feature_type", default=None)
    if legacy_feature_type is not None and OmegaConf.select(conf, "model.feature_type", default=None) is None:
        defaults.model.feature_type = legacy_feature_type
    return OmegaConf.merge(defaults, conf)


def outputs_need_decoder(model) -> bool:
    """True for models whose rays carry learned features (Neural Harmonic Textures) rather than RGB."""
    from threedgrut.model.features import Features

    return model.feature_type == Features.Type.NHT


def render_outputs(model, gpu_batch, feature_decoder=None, post_processing=None, center_ray_encoding=False) -> dict:
    """Renders a batch and applies the output pipeline of the test pass (feature decoder, background,
    post-processing), as in ``_render_all_upstream``.

    Besides the upstream keys (``pred_features`` is the final image), the returned dict holds
      - ``pred_rgb``: the final image (alias of ``pred_features``),
      - ``pred_rgb_raw`` / ``pred_opacity_raw``: premultiplied colour and opacity over a transparent
        background, i.e. after the feature decoder but before the background and post-processing
        (used for sort-last compositing).
    """
    if feature_decoder is None and outputs_need_decoder(model):
        raise ValueError("render_outputs: this model renders learned features and needs its feature_decoder")
    outputs = model(gpu_batch)
    if feature_decoder is not None:
        outputs = apply_feature_decoder(
            feature_decoder, outputs, gpu_batch, training=False, center_ray_encoding=center_ray_encoding
        )
    outputs["pred_rgb_raw"] = outputs["pred_features"]
    outputs["pred_opacity_raw"] = outputs["pred_opacity"]
    outputs = apply_background(model.background, outputs, gpu_batch, training=False)
    if post_processing is not None:
        outputs = apply_post_processing(post_processing, outputs, gpu_batch, training=False)
    outputs["pred_rgb"] = outputs["pred_features"]
    return outputs


class Renderer:
    """Renders the test split of a dataset with a trained model and reports metrics.

    Two local evaluation flavors exist (``volume_eval``):
      - False: upstream 3DGRUT evaluation (``_render_all_upstream``): metrics on the raw
        renders, TensorBoard test scalars/images, best/worst PSNR images, inference time.
      - True: per-domain evaluation used by the in-situ volume pipeline (``_render_all_local``):
        metrics on [0, 1]-clipped renders, GT|pred|diff triplets, and
        ``phase1-metrics.json`` / ``phase1-render-timing.json`` in ``out_dir``.
    """

    def __init__(
        self,
        model,
        conf,
        global_step,
        out_dir,
        path="",
        save_gt=True,
        writer=None,
        compute_extra_metrics=True,
        post_processing=None,
        feature_decoder=None,
        volume_eval: bool | None = None,
    ) -> None:

        if path:  # Replace the path to the test data
            conf.path = path

        self.model = model
        self.out_dir = out_dir
        self.save_gt = save_gt
        self.path = path
        self.conf = conf
        self.global_step = global_step
        self.volume_eval = bool(conf.get("volume_eval", False)) if volume_eval is None else bool(volume_eval)
        self.dataset, self.dataloader = self.create_test_dataloader(conf)
        self.writer = writer
        self.compute_extra_metrics = compute_extra_metrics
        self.post_processing = post_processing
        self.feature_decoder = feature_decoder

        if conf.model.background.color == "black":
            self.bg_color = torch.zeros((3,), dtype=torch.float32, device="cuda")
        elif conf.model.background.color == "white":
            self.bg_color = torch.ones((3,), dtype=torch.float32, device="cuda")
        else:
            assert False, f"{conf.model.background.color} is not a supported background color."

    def create_test_dataloader(self, conf):
        """Create the test dataloader for the given configuration."""
        from threedgrut.datasets.utils import configure_dataloader_for_platform

        dataset = datasets.make_test(name=conf.dataset.type, config=conf)

        # Configure DataLoader arguments for the current platform
        dataloader_kwargs = configure_dataloader_for_platform(
            {
                "num_workers": 2 if self.volume_eval else 8,
                "batch_size": 1,
                "shuffle": False,
                "collate_fn": None,
            }
        )

        dataloader = torch.utils.data.DataLoader(dataset, **dataloader_kwargs)
        return dataset, dataloader

    @classmethod
    def from_checkpoint(
        cls, checkpoint_path, out_dir, path="", save_gt=True, writer=None, model=None, computes_extra_metrics=True
    ):
        """Loads checkpoint for test path.
        If path is stated, it will override the test path in checkpoint.
        If model is None, it will be loaded base on the
        """

        checkpoint = torch.load(checkpoint_path, weights_only=False)
        global_step = checkpoint["global_step"]

        conf = checkpoint["config"]
        _apply_eval_overrides(conf)

        # Configs without `volume_eval` / `run_name_timestamp` (e.g. checkpoints of the paper's runs):
        # checkpoints that carry an object_bbox come from the in-situ volume pipeline and keep its behavior.
        legacy_volume_ckpt = "object_bbox" in checkpoint
        volume_eval = conf.get("volume_eval")
        if volume_eval is None:
            volume_eval = legacy_volume_ckpt
        timestamp = conf.get("run_name_timestamp")
        if timestamp is None:
            timestamp = not legacy_volume_ckpt
        conf = complete_legacy_config(conf)

        object_name = Path(conf.path).stem
        experiment_name = conf["experiment_name"]
        writer, out_dir, run_name = create_summary_writer(
            conf, object_name, out_dir, experiment_name, use_wandb=False, timestamp=timestamp
        )

        if model is None:
            # Initialize the model and the optix context
            model = MixtureOfGaussians(conf)
            # Initialize the parameters from checkpoint
            model.init_from_checkpoint(checkpoint, setup_optimizer=False)
        model.build_acc()

        # Load post-processing if present in checkpoint
        post_processing = None
        method = conf.post_processing.method
        if "post_processing" in checkpoint and method == "linear-to-srgb":
            from threedgrut.utils.post_processing_linear_to_srgb import (
                LinearToSrgbPostProcessing,
            )

            post_processing = LinearToSrgbPostProcessing()
            post_processing.load_state_dict(checkpoint["post_processing"]["module"])
            post_processing = post_processing.to("cuda")
            logger.info("Linear-to-sRGB post-processing loaded from checkpoint")
        elif "post_processing" in checkpoint and method == "ppisp":
            from ppisp import PPISP, PPISPConfig

            # Derive config from training settings to match trainer.py
            use_controller = conf.post_processing.get("use_controller", True)
            n_distillation_steps = conf.post_processing.get("n_distillation_steps", 5000)
            if use_controller and n_distillation_steps > 0:
                main_training_steps = conf.n_iterations - n_distillation_steps
                controller_activation_ratio = main_training_steps / conf.n_iterations
                controller_distillation = True
            elif use_controller:
                controller_activation_ratio = 0.8
                controller_distillation = False
            else:
                controller_activation_ratio = 0.0
                controller_distillation = False

            ppisp_config = PPISPConfig(
                use_controller=use_controller,
                controller_distillation=controller_distillation,
                controller_activation_ratio=controller_activation_ratio,
            )

            post_processing = PPISP.from_state_dict(checkpoint["post_processing"]["module"], config=ppisp_config)
            post_processing = post_processing.to("cuda")
            num_cameras = post_processing.crf_params.shape[0]
            num_frames = post_processing.exposure_params.shape[0]
            logger.info(f"📷 {method.upper()} loaded from checkpoint: {num_cameras} cameras, {num_frames} frames")

        # Load feature decoder for nht models
        feature_decoder = None
        if "feature_decoder" in checkpoint:
            from threedgrut.model.feature_decoder import FeatureDecoder
            from threedgrut.model.features import Features

            if model.feature_type == Features.Type.NHT:
                conf_model = conf.model
                dec = conf_model.nht_decoder
                hidden_dim = dec.hidden_dim
                num_layers = getattr(dec, "num_layers", 4)
                dir_encoding = getattr(dec, "dir_encoding", "SphericalHarmonics")
                dir_encoding_degree = getattr(dec, "dir_encoding_degree", 3)
                sh_scale = getattr(dec, "sh_scale", 1.0)
                output_activation = getattr(dec, "output_activation", "Sigmoid")
                unpremultiply_alpha = getattr(dec, "unpremultiply_alpha", False)
                ema_decay = getattr(dec, "ema_decay", 0.0)
                ema_start_step = getattr(dec, "ema_start_step", 0)
                feature_decoder = FeatureDecoder(
                    ray_feature_dim=model.ray_feature_dim,
                    hidden_dim=hidden_dim,
                    num_layers=num_layers,
                    dir_encoding=dir_encoding,
                    dir_encoding_degree=dir_encoding_degree,
                    sh_scale=sh_scale,
                    output_activation=output_activation,
                    ema_decay=ema_decay,
                    ema_start_step=ema_start_step,
                    unpremultiply_alpha=unpremultiply_alpha,
                ).to("cuda")
                feature_decoder.load_state_dict(checkpoint["feature_decoder"]["module"])
                ema_state = checkpoint["feature_decoder"].get("ema")
                if ema_state is not None:
                    feature_decoder.load_ema_state_dict(ema_state)
                    feature_decoder.apply_ema_shadow()
                feature_decoder.eval()
                logger.info("🎨 Feature decoder loaded from checkpoint")

        return Renderer(
            model=model,
            conf=conf,
            global_step=global_step,
            out_dir=out_dir,
            path=path,
            save_gt=save_gt,
            writer=writer,
            compute_extra_metrics=computes_extra_metrics,
            post_processing=post_processing,
            feature_decoder=feature_decoder,
            volume_eval=volume_eval,
        )

    @classmethod
    def from_ply(
        cls,
        ply_path,
        out_dir,
        path: str = "",
        save_gt: bool = True,
        writer=None,
        checkpoint_path: str | None = None,
        computes_extra_metrics: bool = True,
        data_root: str = "",
    ):
        ply_path = Path(ply_path)
        ply_dir = ply_path.parent

        if checkpoint_path is None:
            checkpoint_path = ply_dir / "ckpt_last.pt"
        else:
            checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found for PLY-based render: {checkpoint_path}")

        # Load checkpoint for config & metadata only
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        global_step = checkpoint.get("global_step", 0)

        conf = complete_legacy_config(checkpoint["config"])
        _apply_eval_overrides(conf)

        # Capture the ORIGINAL path from the checkpoint before any override
        original_path = getattr(conf, "path", None)

        # CLI / caller override for dataset path (full-dataset, etc.)
        if path:
            conf.path = path

        # We do NOT call create_summary_writer here; we just use out_dir as provided.
        out_dir = str(out_dir)
        os.makedirs(out_dir, exist_ok=True)

        # The PLY holds spherical-harmonics Gaussians only (MixtureOfGaussians.init_from_ply); post-processing
        # modules and NHT feature decoders stored in the checkpoint are not restored here.
        if OmegaConf.select(conf, "post_processing.method", default=None):
            raise NotImplementedError("Renderer.from_ply does not support post-processing (post_processing.method)")

        # Initialize model from config, then load Gaussians from PLY
        model = MixtureOfGaussians(conf)

        # Avoid optimizer/scheduler setup here; we only need params for rendering.
        model.init_from_ply(str(ply_path), init_model=False)
        model.validate_fields()
        model.build_acc()

        # The domain AABB (insitu.io.metadata.read_domain_core_bounds: bbox.json, else the domain's or the split's
        # metadata.json core_bounds) is looked up in the training data path stored in the checkpoint (e.g.
        # data/skull-2/domain_0). A caller can instead supply data_root (the decomposed data root, e.g.
        # data/skull-2); the domain subfolder is then taken from object_name_override in the config.
        from insitu.compositing import aabb_from_bounds
        from insitu.io.metadata import read_domain_core_bounds
        from insitu.naming import is_domain_path

        bbox_search_path = None
        if data_root:
            obj_override = getattr(conf, "object_name_override", None)
            if obj_override:
                bbox_search_path = Path(data_root).resolve() / obj_override
        if bbox_search_path is None and original_path is not None:
            bbox_search_path = Path(original_path).resolve()

        if bbox_search_path is not None:
            bounds = read_domain_core_bounds(bbox_search_path)
            if bounds is not None:
                model.object_bbox = aabb_from_bounds(bounds, device="cuda")
            elif is_domain_path(bbox_search_path):
                # A domain rendered without its AABB would show its ghost layer and overlap its neighbours.
                raise FileNotFoundError(
                    f"No core bounds for domain {bbox_search_path}: neither bbox.json nor core_bounds in its "
                    f"metadata.json or in {bbox_search_path.parent / 'metadata.json'} (pass data_root / --data-root "
                    f"if the data moved since training)"
                )
            # else: a full (undecomposed) dataset renders unclipped

        # No tensorboard writer by default for distributed PLY renders
        writer = None

        return Renderer(
            model=model,
            conf=conf,
            global_step=global_step,
            out_dir=out_dir,
            path="",
            save_gt=save_gt,
            writer=writer,
            compute_extra_metrics=computes_extra_metrics,
            volume_eval=True,
        )

    @classmethod
    def from_preloaded_model(
        cls,
        model,
        out_dir,
        path="",
        save_gt=True,
        writer=None,
        global_step=None,
        compute_extra_metrics=False,
        post_processing=None,
        feature_decoder=None,
    ):
        """Loads checkpoint for test path."""

        conf = model.conf
        if global_step is None:
            global_step = ""
        model.build_acc()
        return Renderer(
            model=model,
            conf=conf,
            global_step=global_step,
            out_dir=out_dir,
            path=path,
            save_gt=save_gt,
            writer=writer,
            compute_extra_metrics=compute_extra_metrics,
            post_processing=post_processing,
            feature_decoder=feature_decoder,
        )

    def render_outputs(self, gpu_batch) -> dict:
        """``render_outputs`` with this renderer's model, feature decoder and post-processing."""
        return render_outputs(
            self.model,
            gpu_batch,
            feature_decoder=self.feature_decoder,
            post_processing=self.post_processing,
            center_ray_encoding=bool(
                OmegaConf.select(self.conf, "model.nht_decoder.center_ray_encoding", default=False)
            ),
        )

    @torch.no_grad()
    def render_all(self, composite: bool = False):
        """Render all test views.

        Args:
            composite: If True, every MPI rank renders its own domain and the frames are
                composited with IceT (``_render_all_distributed``; all ranks must call this).
                If False, this process evaluates its own model only (``render_local``).
        """
        if composite:
            return self._render_all_distributed()
        return self.render_local()

    @torch.no_grad()
    def render_local(self):
        """Single-rank evaluation of the test split, in the flavor selected by ``volume_eval``."""
        if self.volume_eval:
            return self._render_all_local()
        return self._render_all_upstream()

    @torch.no_grad()
    def _render_all_upstream(self):
        """Render all the images in the test dataset and log the metrics (upstream 3DGRUT evaluation)."""

        # Criterions that we log during training
        criterions = {"psnr": PeakSignalNoiseRatio(data_range=1).to("cuda")}

        if self.compute_extra_metrics:
            criterions |= {
                "ssim": StructuralSimilarityIndexMeasure(data_range=1.0).to("cuda"),
                "lpips": LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=True).to("cuda"),
            }

        output_path_renders = os.path.join(self.out_dir, f"ours_{int(self.global_step)}", "renders")
        os.makedirs(output_path_renders, exist_ok=True)

        if self.save_gt:
            output_path_gt = os.path.join(self.out_dir, f"ours_{int(self.global_step)}", "gt")
            os.makedirs(output_path_gt, exist_ok=True)

        psnr = []
        ssim = []
        lpips = []
        cc_psnr = []
        cc_ssim = []
        cc_lpips = []
        inference_time = []

        best_psnr = -1.0
        worst_psnr = 2**16 * 1.0

        best_psnr_img = None
        best_psnr_img_gt = None

        worst_psnr_img = None
        worst_psnr_img_gt = None

        logger.start_progress(task_name="Rendering", total_steps=len(self.dataloader), color="orange1")

        for iteration, batch in enumerate(self.dataloader):

            # Get the GPU-cached batch
            gpu_batch = self.dataset.get_gpu_batch_with_intrinsics(batch)

            # Compute the outputs of a single batch
            outputs = self.model(gpu_batch)
            if self.feature_decoder is not None:
                outputs = apply_feature_decoder(
                    self.feature_decoder,
                    outputs,
                    gpu_batch,
                    training=False,
                    center_ray_encoding=bool(getattr(self.conf.model.nht_decoder, "center_ray_encoding", False)),
                )
            outputs = apply_background(self.model.background, outputs, gpu_batch, training=False)

            # Apply post-processing
            if self.post_processing is not None:
                outputs = apply_post_processing(self.post_processing, outputs, gpu_batch, training=False)

            pred_features_full = outputs["pred_features"]
            rgb_gt_full = gpu_batch.rgb_gt

            # The values are already alpha composited with the background
            torchvision.utils.save_image(
                pred_features_full.squeeze(0).permute(2, 0, 1),
                os.path.join(output_path_renders, "{0:05d}".format(iteration) + ".png"),
            )
            pred_img_to_write = pred_features_full[-1].clip(0, 1.0)
            gt_img_to_write = rgb_gt_full[-1].clip(0, 1.0)

            if self.save_gt:
                torchvision.utils.save_image(
                    rgb_gt_full.squeeze(0).permute(2, 0, 1),
                    os.path.join(output_path_gt, "{0:05d}".format(iteration) + ".png"),
                )

            # Compute the loss
            psnr_single_img = criterions["psnr"](outputs["pred_features"], gpu_batch.rgb_gt).item()
            psnr.append(psnr_single_img)  # evaluation on valid rays only
            logger.info(f"Frame {iteration}, PSNR: {psnr[-1]}")

            if psnr_single_img > best_psnr:
                best_psnr = psnr_single_img
                best_psnr_img = pred_img_to_write
                best_psnr_img_gt = gt_img_to_write

            if psnr_single_img < worst_psnr:
                worst_psnr = psnr_single_img
                worst_psnr_img = pred_img_to_write
                worst_psnr_img_gt = gt_img_to_write

            # evaluate on full image
            ssim.append(
                criterions["ssim"](
                    pred_features_full.permute(0, 3, 1, 2),
                    rgb_gt_full.permute(0, 3, 1, 2),
                ).item()
            )
            lpips.append(
                criterions["lpips"](
                    pred_features_full.clip(0, 1).permute(0, 3, 1, 2),
                    rgb_gt_full.permute(0, 3, 1, 2),
                ).item()
            )

            # Color-corrected metrics
            pred_features_cc = color_correct_affine(pred_features_full, rgb_gt_full)
            cc_psnr.append(criterions["psnr"](pred_features_cc, rgb_gt_full).item())
            cc_ssim.append(
                criterions["ssim"](
                    pred_features_cc.permute(0, 3, 1, 2),
                    rgb_gt_full.permute(0, 3, 1, 2),
                ).item()
            )
            cc_lpips.append(
                criterions["lpips"](
                    pred_features_cc.clip(0, 1).permute(0, 3, 1, 2),
                    rgb_gt_full.permute(0, 3, 1, 2),
                ).item()
            )

            # Record the time
            inference_time.append(outputs["frame_time_ms"])

            logger.log_progress(task_name="Rendering", advance=1, iteration=f"{iteration!s}", psnr=psnr[-1])

        logger.end_progress(task_name="Rendering")

        mean_psnr = np.mean(psnr)
        mean_ssim = np.mean(ssim)
        mean_lpips = np.mean(lpips)
        mean_cc_psnr = np.mean(cc_psnr)
        mean_cc_ssim = np.mean(cc_ssim)
        mean_cc_lpips = np.mean(cc_lpips)
        std_psnr = np.std(psnr)
        mean_inference_time = np.mean(inference_time)

        table = dict(
            mean_psnr=mean_psnr,
            mean_ssim=mean_ssim,
            mean_lpips=mean_lpips,
            mean_cc_psnr=mean_cc_psnr,
            mean_cc_ssim=mean_cc_ssim,
            mean_cc_lpips=mean_cc_lpips,
            std_psnr=std_psnr,
        )

        if self.conf.render.enable_kernel_timings:
            table["mean_inference_time"] = f"{'{:.2f}'.format(mean_inference_time)}" + " ms/frame"

        # Save metrics to JSON file
        metrics_json = dict(
            mean_psnr=float(mean_psnr),
            mean_ssim=float(mean_ssim),
            mean_lpips=float(mean_lpips),
            mean_cc_psnr=float(mean_cc_psnr),
            mean_cc_ssim=float(mean_cc_ssim),
            mean_cc_lpips=float(mean_cc_lpips),
            mean_inference_time_ms=float(mean_inference_time),
        )
        metrics_path = os.path.join(self.out_dir, "metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(metrics_json, f, indent=2)
        logger.info(f"📄 Metrics saved to: {metrics_path}")

        logger.log_table(f"⭐ Test Metrics - Step {self.global_step}", record=table)

        if self.writer is not None:
            self.writer.add_scalar("psnr/test", mean_psnr, self.global_step)
            self.writer.add_scalar("ssim/test", mean_ssim, self.global_step)
            self.writer.add_scalar("lpips/test", mean_lpips, self.global_step)
            self.writer.add_scalar("cc_psnr/test", mean_cc_psnr, self.global_step)
            self.writer.add_scalar("cc_ssim/test", mean_cc_ssim, self.global_step)
            self.writer.add_scalar("cc_lpips/test", mean_cc_lpips, self.global_step)
            self.writer.add_scalar("time/inference/test", mean_inference_time, self.global_step)

            if best_psnr_img is not None:
                self.writer.add_images(
                    "image/best_psnr/test",
                    torch.stack([best_psnr_img, best_psnr_img_gt]),
                    self.global_step,
                    dataformats="NHWC",
                )

            if worst_psnr_img is not None:
                self.writer.add_images(
                    "image/worst_psnr/test",
                    torch.stack([worst_psnr_img, worst_psnr_img_gt]),
                    self.global_step,
                    dataformats="NHWC",
                )

        return mean_psnr, std_psnr, mean_inference_time

    @torch.no_grad()
    def _render_all_local(self):
        """Single-rank rendering without compositing (in-situ volume pipeline evaluation)."""
        render_t0 = time.perf_counter()

        criterions = {"psnr": PeakSignalNoiseRatio(data_range=1).to("cuda")}
        if self.compute_extra_metrics:
            criterions["ssim"] = StructuralSimilarityIndexMeasure(data_range=1.0).to("cuda")
            criterions["lpips"] = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=True).to("cuda")

        base_out = os.path.join(self.out_dir, f"ours_{int(self.global_step)}")
        output_path_renders = os.path.join(base_out, "renders")
        output_path_diff = os.path.join(base_out, "diff")
        output_path_gt = os.path.join(base_out, "gt") if self.save_gt else None

        os.makedirs(output_path_renders, exist_ok=True)
        os.makedirs(output_path_diff, exist_ok=True)
        if output_path_gt:
            os.makedirs(output_path_gt, exist_ok=True)

        logger.start_progress("Rendering", total_steps=len(self.dataloader), color="orange1")

        stats = {"psnr": [], "ssim": [], "lpips": [], "render_time_ms": []}

        for iteration, batch in enumerate(self.dataloader):
            gpu_batch = self.dataset.get_gpu_batch_with_intrinsics(batch)

            # Time only the model inference (rendering)
            torch.cuda.synchronize()
            render_start = time.perf_counter()
            outputs = self.render_outputs(gpu_batch)
            torch.cuda.synchronize()
            render_end = time.perf_counter()
            stats["render_time_ms"].append((render_end - render_start) * 1000.0)

            # Metrics and saved images use renders clipped to [0, 1]; the raw renders can
            # slightly exceed 1, which SSIM/LPIPS reject.
            pred_rgb_clipped = outputs["pred_rgb"].clip(0, 1.0)
            gt_rgb_clipped = gpu_batch.rgb_gt.clip(0, 1.0)

            pred_img = pred_rgb_clipped[0]
            gt_img = gt_rgb_clipped[0]

            current_psnr = criterions["psnr"](pred_rgb_clipped, gt_rgb_clipped).item()
            stats["psnr"].append(current_psnr)

            if self.compute_extra_metrics:
                pred_permuted = pred_rgb_clipped.permute(0, 3, 1, 2)
                gt_permuted = gt_rgb_clipped.permute(0, 3, 1, 2)
                stats["ssim"].append(criterions["ssim"](pred_permuted, gt_permuted).item())
                stats["lpips"].append(criterions["lpips"](pred_permuted, gt_permuted).item())

            # Calculate Absolute Difference Map
            diff_map = torch.abs(pred_img - gt_img)

            # Triplet: [GT | Pred | Diff]
            triplet_img = torch.cat([gt_img, pred_img, diff_map], dim=1)

            # Save images
            torchvision.utils.save_image(
                triplet_img.permute(2, 0, 1), os.path.join(output_path_diff, f"{iteration:05d}.png")
            )
            torchvision.utils.save_image(
                pred_img.permute(2, 0, 1), os.path.join(output_path_renders, f"{iteration:05d}.png")
            )
            if output_path_gt:
                torchvision.utils.save_image(
                    gt_img.permute(2, 0, 1), os.path.join(output_path_gt, f"{iteration:05d}.png")
                )

            logger.log_progress("Rendering", advance=1, iteration=iteration, psnr=current_psnr)

        logger.end_progress("Rendering")

        total_time = time.perf_counter() - render_t0
        mean_psnr = float(np.mean(stats["psnr"]))
        std_psnr = float(np.std(stats["psnr"])) if stats["psnr"] else 0.0
        mean_ssim = float(np.mean(stats["ssim"])) if stats["ssim"] else 0.0
        mean_lpips = float(np.mean(stats["lpips"])) if stats["lpips"] else 0.0

        results = {
            "mean_psnr": mean_psnr,
            "total_time_sec": total_time,
        }
        if self.compute_extra_metrics and stats["ssim"]:
            results["mean_ssim"] = mean_ssim
            results["mean_lpips"] = mean_lpips

        logger.log_table(f"Final Results - Step {self.global_step}", record=results)

        # phase1-metrics.json: read by the experiment analysis (experiments/analysis/collect_results.py)
        out_dir = Path(self.out_dir)
        metrics_path = out_dir / "phase1-metrics.json"
        metrics = {
            "mean_psnr": mean_psnr,
            "std_psnr": std_psnr,
            "mean_ssim": mean_ssim,
            "mean_lpips": mean_lpips,
        }
        with metrics_path.open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"[metrics] wrote {metrics_path}")

        # Write timing JSON file
        num_frames = len(stats["psnr"])  # Number of frames rendered
        render_fps = num_frames / total_time if total_time > 0 else None

        # Calculate pure render FPS (model inference only, excluding metrics/saving)
        render_time_sec_total = sum(stats["render_time_ms"]) / 1000.0 if stats["render_time_ms"] else 0.0
        pure_render_fps = float(num_frames / render_time_sec_total) if render_time_sec_total > 0 else None

        timing: Dict[str, Any] = {
            "render_elapsed_sec": total_time,
            "num_frames": num_frames,
            "render_fps": render_fps,
            "icet_requested": False,
            "enable_icet_final": False,
            "mpi_size": 1,
            "composite_frames": 0,
            "composite_time_sec_total": 0.0,
            "composite_fps": None,
            # Pure rendering stats (model inference only)
            "pure_render_time_sec_total": render_time_sec_total,
            "pure_render_fps": pure_render_fps,
        }

        # Add percentile stats for render times
        if stats["render_time_ms"]:
            arr = np.array(stats["render_time_ms"], dtype=np.float64) / 1000.0  # Convert ms to sec
            timing.update(
                {
                    "pure_render_time_sec_mean": float(arr.mean()),
                    "pure_render_time_sec_p50": float(np.percentile(arr, 50)),
                    "pure_render_time_sec_p90": float(np.percentile(arr, 90)),
                    "pure_render_time_sec_p99": float(np.percentile(arr, 99)),
                }
            )

        timing_path = out_dir / "phase1-render-timing.json"
        with timing_path.open("w", encoding="utf-8") as f:
            json.dump(timing, f, indent=2)
        logger.info(f"[timing] wrote {timing_path}")

        return 0

    @torch.no_grad()
    def _render_all_distributed(self):
        """Distributed rendering with IceT compositing. Requires MPI size > 1."""
        # 1. Initialize MPI and load the IceT extension (built on first use)
        from mpi4py import MPI

        from insitu.compositing import CompositeOrder, RGBAStager, gather_domain_boxes, icet_composite, load_icet_extension

        # Per-domain post-processing (e.g. PPISP) cannot be applied before compositing
        if self.post_processing is not None:
            raise NotImplementedError("Composited rendering does not support post-processing (post_processing.method)")

        load_icet_extension()
        mpi_comm = MPI.COMM_WORLD
        mpi_rank, mpi_size = mpi_comm.Get_rank(), mpi_comm.Get_size()

        render_t0 = time.perf_counter()

        # 2. Setup (Rank 0 only handles I/O)
        criterions = {"psnr": PeakSignalNoiseRatio(data_range=1).to("cuda")}
        if self.compute_extra_metrics:
            criterions["ssim"] = StructuralSimilarityIndexMeasure(data_range=1.0).to("cuda")
            criterions["lpips"] = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=True).to("cuda")
        base_out = os.path.join(self.out_dir, f"ours_{int(self.global_step)}")
        output_path_renders = os.path.join(base_out, "renders")
        output_path_diff = os.path.join(base_out, "diff")
        output_path_gt = os.path.join(base_out, "gt") if self.save_gt else None

        if mpi_rank == 0:
            logger.info(f"[Renderer] Starting distributed composite with {mpi_size} ranks.")
            os.makedirs(output_path_renders, exist_ok=True)
            os.makedirs(output_path_diff, exist_ok=True)
            if output_path_gt:
                os.makedirs(output_path_gt, exist_ok=True)
            logger.start_progress("Rendering", total_steps=len(self.dataloader), color="orange1")

        stats = {"psnr": [], "ssim": [], "lpips": [], "comp_time_ms": []}

        # Exact front-to-back order of the domains (boxes gathered once). compositing_bbox, if set, is the real
        # domain box: experiments/benchmarks/benchmark_culling.py's none/gaussian modes keep object_bbox at ±1e6
        # to disable fragment clipping.
        if not hasattr(self.model, "object_bbox") or self.model.object_bbox is None:
            raise RuntimeError(f"Rank {mpi_rank}: object_bbox not initialized.")
        comp_bbox = getattr(self.model, "compositing_bbox", None) or self.model.object_bbox
        orderer = CompositeOrder(gather_domain_boxes(mpi_comm, comp_bbox))
        if mpi_rank == 0 and not orderer.exact:
            logger.warning("Domain boxes are not separable by axis-aligned planes; compositing in centroid-distance order")
        stager = RGBAStager()

        # 3. Main Loop
        for iteration, batch in enumerate(self.dataloader):
            gpu_batch = self.dataset.get_gpu_batch_with_intrinsics(batch)
            outputs = self.render_outputs(gpu_batch)

            # Local render; rank 0 replaces it with the composited frame below
            final_rgb = outputs["pred_rgb"]

            if not hasattr(gpu_batch, "T_to_world"):
                raise AttributeError(f"Rank {mpi_rank}: Batch missing T_to_world.")

            comp_t0 = time.perf_counter()
            order = orderer(gpu_batch.T_to_world[0, :3, 3])

            # Premultiplied RGBA for IceT (fragments outside the domain box are already clipped by the renderer);
            # only the rectangle of visible pixels is copied to the CPU and composited
            rgba_cpu, viewport = stager.stage(outputs["pred_rgb_raw"], outputs["pred_opacity_raw"])

            comp_color = icet_composite(rgba_cpu, order, 0, viewport)

            # Rank 0 uses the composited result
            if mpi_rank == 0:
                stats["comp_time_ms"].append((time.perf_counter() - comp_t0) * 1000)
                final_rgb = comp_color[..., :3].unsqueeze(0).to(outputs["pred_rgb"].device)

            # 4. Result Processing (Rank 0 only)
            if mpi_rank == 0:
                pred_img = final_rgb[0].clip(0, 1.0)
                gt_img = gpu_batch.rgb_gt[0].clip(0, 1.0)

                # Calculate Absolute Difference Map
                diff_map = torch.abs(pred_img - gt_img)

                # Triplet: [GT | Pred | Diff]
                triplet_img = torch.cat([gt_img, pred_img, diff_map], dim=1)

                # Save Side-by-Side Triplet to diff/
                torchvision.utils.save_image(
                    triplet_img.permute(2, 0, 1), os.path.join(output_path_diff, f"{iteration:05d}.png")
                )

                # Save Clean Render to renders/
                torchvision.utils.save_image(
                    pred_img.permute(2, 0, 1), os.path.join(output_path_renders, f"{iteration:05d}.png")
                )

                if output_path_gt:
                    torchvision.utils.save_image(
                        gt_img.permute(2, 0, 1), os.path.join(output_path_gt, f"{iteration:05d}.png")
                    )

                # Update Metrics
                final_rgb_clipped = final_rgb.clip(0, 1.0)
                gt_rgb_clipped = gpu_batch.rgb_gt.clip(0, 1.0)
                current_psnr = criterions["psnr"](final_rgb_clipped, gt_rgb_clipped).item()
                stats["psnr"].append(current_psnr)

                if self.compute_extra_metrics:
                    pred_permuted = final_rgb_clipped.permute(0, 3, 1, 2)
                    gt_permuted = gt_rgb_clipped.permute(0, 3, 1, 2)
                    stats["ssim"].append(criterions["ssim"](pred_permuted, gt_permuted).item())
                    stats["lpips"].append(criterions["lpips"](pred_permuted, gt_permuted).item())

                logger.log_progress("Rendering", advance=1, iteration=iteration, psnr=stats["psnr"][-1])

        # 5. Finalize
        if mpi_rank == 0:
            logger.end_progress("Rendering")
            total_time = time.perf_counter() - render_t0
            mean_psnr = float(np.mean(stats["psnr"]))
            std_psnr = float(np.std(stats["psnr"])) if stats["psnr"] else 0.0

            results = {
                "mean_psnr": mean_psnr,
                "total_time_sec": total_time,
                "avg_comp_ms": np.mean(stats["comp_time_ms"]) if stats["comp_time_ms"] else 0.0,
                "mpi_size": mpi_size,
            }
            logger.log_table(f"Final Results - Step {self.global_step}", record=results)

            # phase2-metrics.json (distributed rendering with IceT compositing): read by the experiment analysis
            out_dir = Path(self.out_dir)
            parent_dir = out_dir.resolve().parent
            parent_dir.mkdir(parents=True, exist_ok=True)
            metrics_path = parent_dir / "phase2-metrics.json"

            mean_ssim = float(np.mean(stats["ssim"])) if stats["ssim"] else 0.0
            mean_lpips = float(np.mean(stats["lpips"])) if stats["lpips"] else 0.0

            metrics = {
                "mean_psnr": mean_psnr,
                "std_psnr": std_psnr,
                "mean_ssim": mean_ssim,
                "mean_lpips": mean_lpips,
            }
            with metrics_path.open("w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2)
            logger.info(f"[metrics] wrote {metrics_path}")

            # Write timing JSON file with composite stats
            composite_frames = len(stats["comp_time_ms"])
            composite_time_sec_total = sum(stats["comp_time_ms"]) / 1000.0 if stats["comp_time_ms"] else 0.0
            composite_fps = float(composite_frames / composite_time_sec_total) if composite_time_sec_total > 0 else None
            num_frames = len(stats["psnr"])  # Total frames rendered
            render_fps = num_frames / total_time if total_time > 0 else None

            timing: Dict[str, Any] = {
                "render_elapsed_sec": total_time,
                "num_frames": num_frames,
                "render_fps": render_fps,
                "icet_requested": True,
                "enable_icet_final": True,
                "mpi_size": mpi_size,
                "composite_frames": composite_frames,
                "composite_time_sec_total": composite_time_sec_total,
                "composite_fps": composite_fps,
            }

            if stats["comp_time_ms"]:
                arr = np.array(stats["comp_time_ms"], dtype=np.float64) / 1000.0  # Convert ms to sec
                timing.update(
                    {
                        "composite_time_sec_mean": float(arr.mean()),
                        "composite_time_sec_p50": float(np.percentile(arr, 50)),
                        "composite_time_sec_p90": float(np.percentile(arr, 90)),
                        "composite_time_sec_p99": float(np.percentile(arr, 99)),
                    }
                )

            timing_path = parent_dir / "phase2-render-timing.json"
            with timing_path.open("w", encoding="utf-8") as f:
                json.dump(timing, f, indent=2)
            logger.info(f"[timing] wrote {timing_path}")

            return 0

        return 0
