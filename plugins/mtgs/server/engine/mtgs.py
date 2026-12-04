# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np
from collections import OrderedDict
import torch
from pyquaternion import Quaternion

try:
    from gsplat.rendering import rasterization
except ImportError:
    print("Please install gsplat>=1.0.0")

from .base_renderer import BaseRenderer, RenderState
from .gaussian_model.rigid_object import RigidPortableSubModel as RigidModel
from .gaussian_model.rigid_object_mirrored import (
    MirroredRigidPortableSubModel as MirroredModel,
)
from .gaussian_model.vanilla_gaussian_splatting import (
    VanillaPortableGaussianModel as VanillaModel,
)
from .utils.gaussian_utils import matrix_to_quaternion, quat_to_angle, quat_to_rotmat
from .utils.geometry_utils import Sim2
from .utils.portable_utils import AttrDict, convert_to_attribute_dict

logger = logging.getLogger(__name__)


_INVERSE_RECTIFICATION_MAPS: "OrderedDict[tuple, tuple]" = OrderedDict()
_INVERSE_RECTIFICATION_MAPS_MAX = 64


def _inverse_rectification_map(intrinsic, distortion, width, height):
    # The maps depend only on the camera model, which repeats across scenes, and cost ~0.5 s per camera.
    key = (intrinsic.tobytes(), distortion.tobytes(), int(width), int(height))
    maps = _INVERSE_RECTIFICATION_MAPS.get(key)
    if maps is None:
        new_intrinsic, _ = cv2.getOptimalNewCameraMatrix(
            intrinsic, distortion, (width, height), 1
        )
        maps = (
            new_intrinsic,
            cv2.initInverseRectificationMap(
                intrinsic, distortion, None, new_intrinsic, (width, height), cv2.CV_32FC1
            ),
        )
        _INVERSE_RECTIFICATION_MAPS[key] = maps
        while len(_INVERSE_RECTIFICATION_MAPS) > _INVERSE_RECTIFICATION_MAPS_MAX:
            _INVERSE_RECTIFICATION_MAPS.popitem(last=False)
    return maps


def _fisheye_render_map(intrinsic, distortion, width, height):
    """How an OpenCV fisheye camera is rendered: a pinhole render covering every fisheye pixel's ray, at half the
    fisheye's focal length (the students read these frames at a third of their size or less), and the map from each
    fisheye pixel to that render.

    Returns:
        (the pinhole intrinsic, (render width, render height), (map_x, map_y) of the fisheye's size, for cv2.remap)
    """
    key = ("fisheye", intrinsic.tobytes(), distortion.tobytes(), int(width), int(height))
    maps = _INVERSE_RECTIFICATION_MAPS.get(key)
    if maps is None:
        u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
        pixels = np.stack([u, v], axis=-1).reshape(-1, 1, 2)
        rays = cv2.fisheye.undistortPoints(pixels, intrinsic.astype(np.float64), distortion.astype(np.float64))
        rays = rays.reshape(height, width, 2)
        focal = 0.5 * np.array([intrinsic[0, 0], intrinsic[1, 1]])
        half = np.ceil(np.abs(rays).max(axis=(0, 1)) * focal) + 1
        render_width, render_height = int(2 * half[0]), int(2 * half[1])
        center = (np.array([render_width, render_height]) - 1) / 2
        render_intrinsic = np.array([[focal[0], 0.0, center[0]], [0.0, focal[1], center[1]], [0.0, 0.0, 1.0]])
        remap = tuple((rays[..., i] * focal[i] + center[i]).astype(np.float32) for i in range(2))
        maps = (render_intrinsic, (render_width, render_height), remap)
        _INVERSE_RECTIFICATION_MAPS[key] = maps
        while len(_INVERSE_RECTIFICATION_MAPS) > _INVERSE_RECTIFICATION_MAPS_MAX:
            _INVERSE_RECTIFICATION_MAPS.popitem(last=False)
    return maps


def _normalize_asset_id(asset_id: str) -> str:
    """Strip trailing '-NNN' version suffix from an asset ID (e.g. 'scene-001' → 'scene')."""
    if len(asset_id) > 4 and asset_id[-4] == "-":
        return asset_id[:-4]
    return asset_id


MODEL_MAPPING = {
    "VanillaGaussianSplattingModel": VanillaModel,
    "SkyboxGaussianSplattingModel": VanillaModel,
    "RigidSubModel": RigidModel,
    "MirroredRigidSubModel": MirroredModel,
    "DeformableSubModel": None,
}


def auto_submodel(atom_asset):
    if not isinstance(atom_asset, AttrDict):
        atom_asset = convert_to_attribute_dict(atom_asset)
    original_model_type = atom_asset.config.type
    return MODEL_MAPPING[original_model_type]


class MTGS(BaseRenderer):
    def __init__(
        self,
        *args,
        asset_folder_path: Union[str, Path],
        enable_collider: bool = False,
        render_depth: bool = False,
        rasterize_mode: str = "classic",
        radius_clip: float = 0.0,
        background_color: Union[str, Tuple] = "black",
        direct_fisheye: Optional[bool] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        # Off by default: an OpenCV fisheye camera is rendered as a wide pinhole image and remapped. On: it is rendered
        # natively by gsplat (3DGUT, camera_model="fisheye") at the camera's own size. None reads MTGS_DIRECT_FISHEYE.
        if direct_fisheye is None:
            direct_fisheye = os.environ.get("MTGS_DIRECT_FISHEYE", "").lower() in ("1", "true", "yes")
        self.direct_fisheye = bool(direct_fisheye)
        self._camera_render = []
        self.enable_collider = enable_collider
        self.render_depth = render_depth
        self.rasterize_mode = rasterize_mode
        self.radius_clip = radius_clip
        self.bg_color = self._init_background_color(background_color)
        self.asset_manager = MTGSAssetManager(Path(asset_folder_path), self.device)
        self.sensor_caches = None
        self.world_to_nre = None

    def _init_background_color(self, background_color):
        if isinstance(background_color, str):
            if background_color == "random":
                background = torch.rand(3, device=self.device)
            elif background_color == "white":
                background = torch.ones(3, device=self.device)
            elif background_color == "black":
                background = torch.zeros(3, device=self.device)
            else:
                raise ValueError(f"Unknown background color {background_color}")
            return background
        elif isinstance(background_color, tuple):
            assert len(background_color) == 3
            for color in background_color:
                assert 0 <= color <= 255
            return torch.tensor(background_color, device=self.device).float() / 255.0

    @property
    def background_color(self) -> torch.Tensor:
        return self.bg_color.to(self.device)

    def _prepare_metas(self):
        self.model_types = {}
        self.node_types = {}
        self.submodel_names = {}
        self.timestamp = None
        # Cache key for `update_world` -- includes the set of agents present, not
        # just the timestamp, so that requests with the same t but different
        # agent membership (e.g. warmup with empty traffic vs first real frame
        # with full traffic) correctly miss the cache.
        self._world_cache_key = None
        self._active_asset_tokens = ()
        self.sensor_mapping = {}

    def _init_gaussian_models(self):
        if hasattr(self, "gaussian_models"):
            del self.gaussian_models
            torch.cuda.empty_cache()
        self.gaussian_models = torch.nn.ParameterDict()

    @property
    def num_submodels(self):
        return len(self.node_types.keys())

    @property
    def num_cameras(self):
        return len(self.sensor_mapping.keys())

    def reset(self, current_scene_id, asset_id: Optional[str] = None, **kwargs):
        if asset_id is None:
            asset_id = current_scene_id

        reset_asset = self.asset_manager.reset(asset_id)
        if reset_asset:
            self._prepare_metas()
            self._init_gaussian_models()
            self.set_asset(self.asset_manager.background_asset_dict)
            self.sensor_caches = None

        self.world_to_nre = None
        self._scene_id = current_scene_id
        self.mtgs_agent2states = {}  # populated by calibrate_agent_state() after reset
        self._initialized = True
        logger.info(
            f"Renderer reset completed for scene {current_scene_id} (asset: {asset_id})"
        )

    def set_world_to_nre(self, world_to_nre: np.ndarray):
        self.world_to_nre = world_to_nre
        logger.info(
            f"Set world_to_nre transformation: translation={world_to_nre[:3, 3]}"
        )

    def calibrate_agent_state(self, ego2globals: Optional[torch.Tensor] = None):
        mtgs_agent2states = {}

        if ego2globals is not None:
            if isinstance(ego2globals, np.ndarray):
                ego2globals_tensor = torch.tensor(
                    ego2globals, dtype=torch.float64, device=self.device
                )
            else:
                ego2globals_tensor = ego2globals.to(
                    dtype=torch.float64, device=self.device
                )

            if ego2globals_tensor.ndim == 2:
                ego2globals_tensor = ego2globals_tensor.unsqueeze(0)

            mtgs_ego2globals_trans = ego2globals_tensor[:, :3, 3]
            mtgs_ego2globals_quat = matrix_to_quaternion(ego2globals_tensor[:, :3, :3])

            mtgs_agent2states["ego"] = {
                "translation": mtgs_ego2globals_trans,
                "rotation": mtgs_ego2globals_quat,
            }

        for asset_token, model_name in self.submodel_names.items():
            if self.node_types[asset_token] != "na":
                continue

            if self.gaussian_models[model_name].static_in_log:
                continue

            in_frame_mask = self.gaussian_models[model_name].log_trans[:, 2] < 1000

            mtgs_agent2states[asset_token] = {
                "translation": self.gaussian_models[model_name]
                .log_trans[in_frame_mask]
                .double(),
                "rotation": self.gaussian_models[model_name]
                .log_quats[in_frame_mask]
                .double(),
            }
        return mtgs_agent2states

    def get_submodel_name(self, token):
        node_type = self.node_types[token]
        if len(node_type) > 3:
            return token
        model_type = self.model_types[token]
        return f"{node_type}_{model_type}_{token}"

    def set_asset(self, asset):
        is_background = "background" in asset.keys()
        if is_background:
            self.recon2global_translation = asset["background"]["config"][
                "recon2world_translation"
            ]

        asset_type = "background" if is_background else "foreground"
        for asset_name in asset.keys():
            logger.debug(f"Loading {asset_type} asset <{asset_name}>...")
            sub_asset = convert_to_attribute_dict(asset[asset_name])
            asset_class = auto_submodel(sub_asset)
            asset_token = asset_name.split("_")[-1]
            if asset_token in ["background", "skybox"]:
                self.node_types[asset_token] = asset_token
            else:
                self.node_types[asset_token] = "na" if is_background else "ia"

            self.model_types[asset_token] = asset_class.MODEL_TYPE
            model_name = self.get_submodel_name(asset_token)
            self.submodel_names[asset_token] = model_name
            self.gaussian_models[model_name] = asset_class(
                asset=sub_asset, model_name=model_name
            )

    @staticmethod
    def get_transform_matrix(rotation, translation):
        if not isinstance(rotation, np.ndarray):
            rotation = rotation.cpu().numpy()
        if not isinstance(translation, np.ndarray):
            translation = translation.cpu().numpy()
        if rotation.ndim == 1:
            rotation = Quaternion(rotation).rotation_matrix
        if translation.ndim == 1:
            translation = np.expand_dims(translation, axis=-1)
        if rotation.ndim == 2:
            rotation = np.expand_dims(rotation, axis=0)
            translation = np.expand_dims(translation, axis=0)

        transform = np.tile(np.eye(4), (rotation.shape[0], 1, 1))
        transform[:, :3, :3] = rotation
        transform[:, :3, 3:4] = translation
        return torch.from_numpy(transform).float()

    def set_sensors(self, sensors, ego2global):
        sensor_names = tuple(sensors.keys())
        if self.sensor_caches is not None and self.sensor_caches[0] == sensor_names:
            _, camera_to_egos, intrinsics, map_inverse_distorts, hw_dict = (
                self.sensor_caches
            )
            camera_to_worlds = torch.einsum("ij,bjk->bik", ego2global, camera_to_egos)
            return camera_to_worlds, intrinsics, map_inverse_distorts, hw_dict

        self.sensor_mapping = {}
        sensor2egos = []
        intrinsics = []
        map_inverse_distorts = []
        camera_render = []
        height, width = None, None
        for idx, (cam_name, cam_info) in enumerate(sensors.items()):
            self.sensor_mapping[cam_name] = idx
            sensor2ego = (
                self.get_transform_matrix(
                    rotation=cam_info["sensor2ego_rotation"],
                    translation=cam_info["sensor2ego_translation"],
                )
                .squeeze()
                .to(self.device)
            )

            intrinsic = np.array(cam_info["intrinsic"])
            distortion = np.array(cam_info["distortion"])
            direct = self.direct_fisheye and cam_info.get("model") == "opencv_fisheye"
            if direct:
                # rendered natively at the camera's size: no pinhole intermediate, no map
                new_intrinsic, map_inverse_distort = intrinsic.astype(np.float64), None
                render_width, render_height = int(cam_info["width"]), int(cam_info["height"])
                camera_render.append({"size": (render_width, render_height), "radial": distortion.astype(np.float32)})
            elif cam_info.get("model") == "opencv_fisheye":
                new_intrinsic, (render_width, render_height), map_inverse_distort = _fisheye_render_map(
                    intrinsic, distortion, cam_info["width"], cam_info["height"]
                )
            else:
                new_intrinsic, map_inverse_distort = _inverse_rectification_map(
                    intrinsic, distortion, cam_info["width"], cam_info["height"]
                )
                render_width, render_height = cam_info["width"], cam_info["height"]
            if not direct:
                camera_render.append({"size": (int(render_width), int(render_height)), "radial": None})

            intrinsic_torch = (
                torch.from_numpy(new_intrinsic).float().to(self.device).squeeze()
            )
            sensor2egos.append(sensor2ego)
            intrinsics.append(intrinsic_torch)
            map_inverse_distorts.append(map_inverse_distort)

            if not self.direct_fisheye:
                assert (height is None) or (
                    height == render_height
                ), "inconsistent height among RGB cameras"
                assert (width is None) or (
                    width == render_width
                ), "inconsistent width among RGB cameras"
            height, width = render_height, render_width

        sensor2egos = torch.stack(sensor2egos, dim=0)
        intrinsics = torch.stack(intrinsics, dim=0)
        height = height if isinstance(height, int) else height.item()
        width = width if isinstance(width, int) else width.item()
        self._camera_render = camera_render
        self.sensor_caches = (
            sensor_names,
            sensor2egos,
            intrinsics,
            map_inverse_distorts,
            {"height": height, "width": width},
        )

        camera_to_worlds = torch.einsum("ij,bjk->bik", ego2global, sensor2egos)
        return (
            camera_to_worlds,
            intrinsics,
            map_inverse_distorts,
            {"height": height, "width": width},
        )

    def update_world(self, timestamp, agent_states):
        cache_key = (timestamp, frozenset(agent_states.keys()))
        if (
            self._world_cache_key == cache_key
            and hasattr(self, "collected_gaussians")
            and self.collected_gaussians
            and "means" in self.collected_gaussians
        ):
            return
        gs_dict = {
            "means": [],
            "scales": [],
            "quats": [],
            "opacities": [],
        }
        active_asset_tokens = []
        for asset_token in self.node_types.keys():
            gaussian_model = self.gaussian_models[self.submodel_names[asset_token]]
            if asset_token in agent_states.keys():
                quat, trans = self.get_agent_pose(
                    asset_token, agent_states[asset_token]
                )
            else:
                quat, trans = None, None

            try:
                gs = gaussian_model.get_global_gaussians(
                    quat=quat,
                    trans=trans,
                    timestamp=timestamp,
                )
                if gs is None:
                    logger.debug(
                        "Skipping inactive asset actor %s at timestamp %s",
                        asset_token,
                        timestamp,
                    )
                    continue
                active_asset_tokens.append(asset_token)
                for k in gs_dict.keys():
                    gs_dict[k].append(gs[k].to(self.device))
            except Exception as e:
                logger.error(
                    f"Error collecting gaussians for {asset_token}: {e}", exc_info=True
                )
                raise

        if not gs_dict["means"]:
            logger.error(
                (
                    f"No gaussians collected in update_world! node_types: {list(self.node_types.keys())}, ",
                    f"agent_states: {list(agent_states.keys())}, timestamp={timestamp}",
                )
            )
            raise RuntimeError(
                f"No gaussians collected - no models available for timestamp {timestamp}"
            )

        try:
            new_collected_gaussians = {}
            for key, value in gs_dict.items():
                new_collected_gaussians[key] = torch.cat(value, dim=0)
            self.collected_gaussians = new_collected_gaussians
            self.timestamp = timestamp
            self._active_asset_tokens = tuple(active_asset_tokens)
            self._world_cache_key = cache_key
        except Exception as e:
            logger.error(f"Failed to merge gaussians: {e}", exc_info=True)
            raise

    def update_gaussian_rgbs(self, camera_to_worlds):
        rgb_list = []
        for asset_token in self._active_asset_tokens:
            gaussian_model = self.gaussian_models[self.submodel_names[asset_token]]
            rgbs = []
            for i in range(camera_to_worlds.shape[0]):
                rgbs.append(
                    gaussian_model.get_gaussian_rgbs(
                        camera_to_worlds=camera_to_worlds[i : i + 1],
                        timestamp=self.timestamp,
                        device=self.device,
                    ).unsqueeze(0)
                )
            rgbs = torch.cat(rgbs, dim=0)
            rgb_list.append(rgbs)

        self.collected_gaussians["rgbs"] = torch.cat(rgb_list, dim=1)

    @torch.no_grad()
    def render(self, render_state: RenderState):
        timestamp = render_state[RenderState.TIMESTAMP]
        agent_states = render_state[RenderState.AGENT_STATE]

        converted_agent_states = {}
        for agent_id, agent_state in agent_states.items():
            agent_state_np = np.array(agent_state, dtype=np.float64)

            if self.local2global_translation_xy is not None:
                agent_state_np[:2] += self.local2global_translation_xy

            if isinstance(self.recon2global_translation, torch.Tensor):
                recon2global_xy = self.recon2global_translation[:2].cpu().numpy()
            else:
                recon2global_xy = np.array(self.recon2global_translation[:2])
            agent_state_np[:2] -= recon2global_xy

            converted_agent_states[agent_id] = agent_state_np

        self.update_world(
            timestamp=timestamp,
            agent_states=converted_agent_states,
        )
        ego2global_raw = self.get_agent_pose(
            "ego", converted_agent_states["ego"], return_matrix=True
        )
        ego2global = ego2global_raw.to(device=self.device, dtype=torch.float32)

        cameras = render_state[RenderState.CAMERAS]
        camera_to_worlds, INTRINSICS, map_inverse_distorts, SHAPE = self.set_sensors(
            sensors=cameras,
            ego2global=ego2global,
        )
        self.update_gaussian_rgbs(camera_to_worlds)

        R = camera_to_worlds[:, :3, :3]
        T = camera_to_worlds[:, :3, 3:4]
        R_inv = R.transpose(1, 2)
        T_inv = -R_inv @ T
        viewmat = self.get_transform_matrix(rotation=R_inv, translation=T_inv).to(
            self.device
        )

        if self.render_depth:
            render_mode = "RGB+ED"
        else:
            render_mode = "RGB"

        if self.direct_fisheye:
            return self._render_direct(
                camera_to_worlds, viewmat, INTRINSICS, map_inverse_distorts,
                render_mode, ego2global_raw, render_state,
            )
        BLOCK_WIDTH = 16
        render, alpha, _ = rasterization(
            means=self.collected_gaussians["means"],
            quats=self.collected_gaussians["quats"],
            scales=self.collected_gaussians["scales"],
            opacities=self.collected_gaussians["opacities"],
            colors=self.collected_gaussians["rgbs"],
            viewmats=viewmat,
            Ks=INTRINSICS.cuda(),
            width=SHAPE["width"],
            height=SHAPE["height"],
            tile_size=BLOCK_WIDTH,
            packed=False,
            near_plane=0.01,
            far_plane=1e10,
            render_mode=render_mode,
            sparse_grad=False,
            absgrad=True,
            rasterize_mode=self.rasterize_mode,
            radius_clip=self.radius_clip,
        )
        alpha = alpha[:, ...]
        rgb = render[:, ..., :3] + (1 - alpha) * self.background_color
        rgb = torch.clamp(rgb, 0.0, 1.0)
        # Scale, truncate to uint8 and flip RGB to BGR on the GPU; the same bytes numpy's astype and cvtColor produced.
        rgb = (rgb * 255).to(torch.uint8).flip(-1).contiguous().cpu().numpy()
        rgb = [rgb[i] for i in range(rgb.shape[0])]

        outputs = {"image": rgb}
        if render_mode == "RGB+ED":
            depth_im = render[:, ..., 3:4]
            depth_im = torch.where(alpha > 0, depth_im, depth_im.detach().max())
            outputs["depth"] = depth_im.cpu().numpy()

        sensor_dict = {}
        for cam_name, cam_idx in self.sensor_mapping.items():
            sensor_dict[cam_name] = {}
            for image_key in outputs.keys():
                sensor_dict[cam_name][image_key] = cv2.remap(
                    outputs[image_key][cam_idx],
                    map_inverse_distorts[cam_idx][0],
                    map_inverse_distorts[cam_idx][1],
                    cv2.INTER_LINEAR,
                )
        return_dict = {
            "cameras": sensor_dict,
            "lidars": {},
        }

        ego2global_nuplan = ego2global_raw.cpu().numpy()
        ego2global_nuplan[:3, 3] = (
            ego2global_nuplan[:3, 3] + self.recon2global_translation[:3]
        )

        meta_data_dict = {"ego2global": ego2global_nuplan, "render_state": render_state}
        return_dict.update(meta_data_dict)
        return return_dict

    def _render_direct(self, camera_to_worlds, viewmat, intrinsics, maps, render_mode, ego2global_raw, render_state):
        """direct_fisheye: cameras of one size and kind are rasterized together, one gsplat call per group; fisheye
        cameras with gsplat's 3DGUT at their own size (no remap), the rest as the pinhole path does."""
        n_cam = camera_to_worlds.shape[0]
        groups = {}
        for i, info in enumerate(self._camera_render):
            groups.setdefault((info["size"], info["radial"] is not None), []).append(i)
        images = [None] * n_cam
        depths = [None] * n_cam
        for ((width, height), fisheye), idx in groups.items():
            ix = torch.as_tensor(idx, device=self.device)
            extra = {}
            if fisheye:
                radial = torch.from_numpy(np.stack([self._camera_render[i]["radial"] for i in idx])).to(self.device)
                extra = dict(with_ut=True, with_eval3d=False, camera_model="fisheye", radial_coeffs=radial)
            render, alpha, _ = rasterization(
                means=self.collected_gaussians["means"],
                quats=self.collected_gaussians["quats"],
                scales=self.collected_gaussians["scales"],
                opacities=self.collected_gaussians["opacities"],
                colors=self.collected_gaussians["rgbs"][ix],
                viewmats=viewmat[ix],
                Ks=intrinsics[ix].cuda(),
                width=width,
                height=height,
                tile_size=16,
                packed=False,
                near_plane=0.01,
                far_plane=1e10,
                render_mode=render_mode,
                sparse_grad=False,
                absgrad=True,
                rasterize_mode=self.rasterize_mode,
                radius_clip=self.radius_clip,
                **extra,
            )
            rgb = render[..., :3] + (1 - alpha) * self.background_color
            rgb = torch.clamp(rgb, 0.0, 1.0)
            rgb = (rgb * 255).to(torch.uint8).flip(-1).contiguous().cpu().numpy()
            if render_mode == "RGB+ED":
                depth_im = render[..., 3:4]
                depth_im = torch.where(alpha > 0, depth_im, depth_im.detach().max()).cpu().numpy()
            for j, i in enumerate(idx):
                images[i] = rgb[j]
                if render_mode == "RGB+ED":
                    depths[i] = depth_im[j]
        outputs = {"image": images}
        if render_mode == "RGB+ED":
            outputs["depth"] = depths
        sensor_dict = {}
        for cam_name, cam_idx in self.sensor_mapping.items():
            sensor_dict[cam_name] = {}
            for image_key in outputs.keys():
                out = outputs[image_key][cam_idx]
                if maps[cam_idx] is not None:
                    out = cv2.remap(out, maps[cam_idx][0], maps[cam_idx][1], cv2.INTER_LINEAR)
                sensor_dict[cam_name][image_key] = out
        ego2global_nuplan = ego2global_raw.cpu().numpy()
        ego2global_nuplan[:3, 3] = ego2global_nuplan[:3, 3] + self.recon2global_translation[:3]
        return {
            "cameras": sensor_dict,
            "lidars": {},
            "ego2global": ego2global_nuplan,
            "render_state": render_state,
        }

    def get_agent_pose(self, name, agent_state, return_matrix=False):
        if name not in self.mtgs_agent2states.keys():
            return None if return_matrix else (None, None)

        mtgs_agent_state = self.mtgs_agent2states[name]

        agent_state_xy = torch.tensor(
            agent_state[:2], device=self.device, dtype=torch.float64
        )
        agent_state_heading = torch.tensor(
            agent_state[-1], device=self.device, dtype=torch.float64
        )

        nearsest_idx = torch.argmin(
            torch.norm(mtgs_agent_state["translation"][:, :2] - agent_state_xy, dim=-1)
        )
        log_trans = mtgs_agent_state["translation"][nearsest_idx]
        log_quat = mtgs_agent_state["rotation"][nearsest_idx]

        log_rot_matrix = quat_to_rotmat(log_quat)
        log_rot_yaw = quat_to_angle(log_quat, focus="yaw")["yaw"]
        heading_diff = agent_state_heading - log_rot_yaw
        cos_vals = torch.cos(heading_diff)
        sin_vals = torch.sin(heading_diff)
        rot_matrix_diff = torch.zeros(3, 3, device=self.device, dtype=torch.float64)
        rot_matrix_diff[0, 0] = cos_vals
        rot_matrix_diff[0, 1] = -sin_vals
        rot_matrix_diff[1, 0] = sin_vals
        rot_matrix_diff[1, 1] = cos_vals
        rot_matrix_diff[2, 2] = 1.0

        new_trans = log_trans.clone()
        new_trans[:2] = agent_state_xy
        new_rot_matrix = rot_matrix_diff @ log_rot_matrix

        if return_matrix:
            agent2global = torch.zeros(4, 4, device=self.device, dtype=torch.float64)
            agent2global[:3, :3] = new_rot_matrix
            agent2global[:3, 3] = new_trans
            agent2global[3, 3] = 1.0
            return agent2global
        else:
            quat = matrix_to_quaternion(new_rot_matrix)
            trans = new_trans
            return quat, trans

    @property
    def local2global_translation_xy(self) -> Optional[np.ndarray]:
        if self.world_to_nre is None:
            return None
        return -self.world_to_nre[:2, 3]


class MTGSAssetManager:
    def __init__(self, asset_folder_path: Path, device: torch.device):
        self.asset_folder_path = asset_folder_path
        self.current_asset_id = None
        self.device = device

    def reset(self, asset_id: str):
        asset_id = _normalize_asset_id(asset_id)

        if self.current_asset_id == asset_id:
            return False

        if getattr(self, "background_asset_dict", None) is not None:
            del self.background_asset_dict
            self.background_asset_dict = None
            torch.cuda.empty_cache()

        self.current_asset_id = asset_id
        self.load_asset()
        return True

    def load_asset(self):
        self.asset_dir = Path(self.asset_folder_path) / self.current_asset_id
        logger.info(f"Loading assets from asset {self.current_asset_id}...")
        background_asset_path = (
            self.asset_dir / "background" / f"{self.current_asset_id}.ckpt"
        )
        self.background_asset_dict = torch.load(
            background_asset_path, map_location=self.device, weights_only=False
        )
        logger.info(
            f"Loaded background asset dict with {len(self.background_asset_dict)} models"
        )

        road_height_map_path = self.asset_dir / "road_height_map"
        road_height_map_file = road_height_map_path / "road_height_map.npy"
        road_height_sim2_file = road_height_map_path / "sim2.json"
        if road_height_map_file.exists() and road_height_sim2_file.exists():
            self.road_height_map = dict(
                map=np.load(road_height_map_file),
                sim2=Sim2.from_json(road_height_sim2_file),
            )
        else:
            # Older MTGS challenge bundles contain only the background checkpoint
            # and video metadata. The current renderer does not consume
            # ``road_height_map`` after loading, so preserve compatibility with
            # those bundles while keeping the richer artifact format supported.
            self.road_height_map = None
            logger.warning(
                "Asset %s has no road_height_map; continuing without it",
                self.current_asset_id,
            )

        video_scene_dict_path = self.asset_dir / "video_scene_dict.pkl"
        self.video_scene_dict = None
        if video_scene_dict_path.exists():
            try:
                import pickle

                with open(video_scene_dict_path, "rb") as f:
                    self.video_scene_dict = pickle.load(f)
                logger.info(f"Loaded video_scene_dict from {video_scene_dict_path}")
            except Exception as e:
                logger.warning(f"Failed to load video_scene_dict.pkl: {e}")

        self.foreground_asset_dir = self.asset_dir / "foreground"
        self.foreground_assets = list(self.foreground_asset_dir.glob("*.ckpt"))


DigitalTwin = MTGS
DigitalTwinAssetManager = MTGSAssetManager
