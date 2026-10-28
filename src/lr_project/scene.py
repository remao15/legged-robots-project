# Copyright (c) 2026 Louis Gevers
# SPDX-License-Identifier: BSD-3-Clause
from typing import Literal

from mjlab.scene import SceneCfg
from mjlab.terrains import TerrainEntityCfg, TerrainGeneratorCfg
from mjlab.sim import SimulationCfg, MujocoCfg
from mjlab.terrains.config import pyramid_stairs, pyramid_stairs_inv

from mjlab.sensor.contact_sensor import ContactSensorCfg, ContactMatch
from mjlab.sensor import RayCastSensorCfg, ObjRef, GridPatternCfg

from lr_project.assets.robots.unitree_go2.go2_constants import get_go2_robot_cfg

FEET_CONTACT_SENSOR = "feet_contact"
BAD_CONTACT_SENSOR = "bad_contact"
TERRAIN_SCAN_SENSOR = "terrain_scan"


def make_scene_cfg(
    num_envs: int,
    terrain: Literal["flat", "stairs"],
    *,
    robot_entity_name: str = "robot",
    control_mode: Literal["pd", "torque"] = "pd",
) -> SceneCfg:
    # Foot contact sensors
    feet_contact = ContactSensorCfg(
        name=FEET_CONTACT_SENSOR,
        primary=ContactMatch(
            mode="geom", pattern=(".*_foot_collision",), entity=robot_entity_name
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        track_air_time=True,
        num_slots=1,
    )

    sensors = [feet_contact]

    if terrain == "stairs":
        # Add terrain scan if doing stairs
        terrain_scan = RayCastSensorCfg(
            name=TERRAIN_SCAN_SENSOR,
            frame=ObjRef(type="body", name="base_link", entity="robot"),
            ray_alignment="yaw",
            pattern=GridPatternCfg(size=(1.6, 1.0), resolution=0.2),
            max_distance=5.0,
            exclude_parent_body=True,
            include_geom_groups=(0,),  # Terrain only.
            debug_vis=True,
        )
        sensors.append(terrain_scan)

    return SceneCfg(
        num_envs=num_envs,
        terrain=_make_terrain_cfg(terrain),
        entities={robot_entity_name: get_go2_robot_cfg(control_mode)},
        sensors=sensors,
    )


def _make_terrain_cfg(terrain: Literal["flat", "stairs"]) -> TerrainEntityCfg:
    if terrain == "flat":
        return TerrainEntityCfg(terrain_type="plane")
    elif terrain == "stairs":
        return TerrainEntityCfg(
            terrain_type="generator",
            terrain_generator=TerrainGeneratorCfg(
                size=(12.0, 12.0),
                difficulty_range=(0.0, 1.0),
                border_width=10.0,
                curriculum=True,
                num_rows=10,
                num_cols=2,
                sub_terrains={
                    "stairs_down": pyramid_stairs(
                        proportion=0.2,
                        step_height_range=(0.0, 0.2),
                        border_width=3.0,
                        platform_width=1.5,
                    ),
                    "stairs_up": pyramid_stairs_inv(
                        proportion=0.2,
                        step_height_range=(0.0, 0.2),
                        border_width=3.0,
                        platform_width=1.5,
                    ),
                },
            ),
        )
    else:
        raise ValueError(f"Unknown terrain type: {terrain!r}")


def make_sim_cfg(timestep_s: float) -> SimulationCfg:
    return SimulationCfg(
        njmax=300,
        contact_sensor_maxmatch=64,
        mujoco=MujocoCfg(
            timestep=timestep_s,
            iterations=10,
            ls_iterations=20,
            ccd_iterations=20,
        ),
    )
