# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Tests for runtime configuration helpers."""

import pytest
from alpasim_runtime import config
from alpasim_runtime.scene_loader import trajdata_provider_config_to_params


def test_rollout_retry_default() -> None:
    assert config.UserSimulatorConfig().max_rollout_retries == 2


def test_usdz_provider_config_defaults() -> None:
    cfg = config.UsdzProviderConfig(data_dir="/data/usdz")

    assert cfg.data_dir == "/data/usdz"
    assert cfg.artifact_cache_size is None


def test_trajdata_provider_config_to_trajdata_params() -> None:
    cfg = config.TrajdataProviderConfig(
        cache_location="/tmp/cache",
        rebuild_cache=True,
        num_workers=8,
        desired_dt=0.05,
        load_vector_map=True,
        dataset=config.TrajdataDatasetConfig(
            name="waymo_train",
            data_dir="/data/waymo",
            extra_params={"some_option": 3},
        ),
    )

    params = trajdata_provider_config_to_params(cfg)

    assert params["desired_data"] == ["waymo_train"]
    assert params["data_dirs"] == {"waymo_train": "/data/waymo"}
    assert params["cache_location"] == "/tmp/cache"
    assert params["rebuild_cache"] is True
    assert params["num_workers"] == 8
    assert params["desired_dt"] == 0.05
    assert params["incl_vector_map"] is True
    assert params["dataset_kwargs"] == {"waymo_train": {"some_option": 3}}


def test_nuplan_config_dir_becomes_one_central_token_per_config_token(tmp_path) -> None:
    (tmp_path / "block.yaml").write_text(
        "!!python/object:nuplan_scripts.utils.config.CentralConfig\n"
        "central_log: 2021.05.12.19.36.12_veh-35_00005_00204\n"
        "central_tokens:\n- 1aa44d46e4ab5bc7\n- 2570fbfdf1835706\n"
        "road_block: !!python/tuple\n- 664450\n- 3997235\n- 664491\n- 3997306\n"
        "road_block_name: 2021.05.12.19.36.12_veh-35_00005_00204-1aa44d46e4ab5bc7\n"
    )
    cfg = config.TrajdataProviderConfig(
        cache_location="/tmp/cache",
        dataset=config.TrajdataDatasetConfig(
            name="nuplan_train",
            data_dir="/data/nuplan",
            extra_params={
                "config_dir": str(tmp_path),
                "num_timesteps_before": 30,
                "num_timesteps_after": 130,
                "asset_base_path": "/data/mtgs",
            },
        ),
    )

    kwargs = trajdata_provider_config_to_params(cfg)["dataset_kwargs"]["nuplan_train"]

    assert kwargs == {
        "central_tokens_config": [
            {
                "central_token": token,
                "logfile": "2021.05.12.19.36.12_veh-35_00005_00204",
                "asset_folder": "2021.05.12.19.36.12_veh-35_00005_00204-1aa44d46e4ab5bc7",
            }
            for token in ("1aa44d46e4ab5bc7", "2570fbfdf1835706")
        ],
        "num_timesteps_before": 30,
        "num_timesteps_after": 130,
    }


def test_trajdata_provider_config_requires_dataset_name() -> None:
    cfg = config.TrajdataProviderConfig(
        cache_location="/tmp/cache",
        dataset=config.TrajdataDatasetConfig(data_dir="/data/nuplan"),
    )

    with pytest.raises(ValueError, match=r"dataset\.name"):
        trajdata_provider_config_to_params(cfg)


def test_trajdata_provider_config_requires_dataset_data_dir() -> None:
    cfg = config.TrajdataProviderConfig(
        cache_location="/tmp/cache",
        dataset=config.TrajdataDatasetConfig(name="nuplan"),
    )

    with pytest.raises(ValueError, match=r"dataset\.data_dir"):
        trajdata_provider_config_to_params(cfg)


def test_trajdata_provider_config_requires_dataset() -> None:
    cfg = config.TrajdataProviderConfig(
        cache_location="/tmp/cache",
    )

    with pytest.raises(ValueError, match=r"scene_provider\.trajdata\.dataset"):
        trajdata_provider_config_to_params(cfg)
