# Copyright (c) 2026 Louis Gevers
# SPDX-License-Identifier: BSD-3-Clause
import numpy as np

from lr_project.rollout import Rollout

GRAVITY = 9.81  # m/s^2
FOOT_RADIUS = 0.022  # m


#############################
# HELPERS (provided)
#############################


def touchdowns(contact: np.ndarray) -> np.ndarray:
    """Step indices where a 1-D contact signal switches from False to True."""
    return np.flatnonzero(~contact[:-1] & contact[1:]) + 1


def lift_offs(contact: np.ndarray) -> np.ndarray:
    """Step indices where a 1-D contact signal switches from True to False."""
    return np.flatnonzero(contact[:-1] & ~contact[1:]) + 1


def phases(contact: np.ndarray, stance: bool) -> list[tuple[int, int]]:
    """Complete stance (or swing) phases of a 1-D contact signal, as
    (start, end) step indices: phase = contact[start:end]. Phases cut off by
    the start or end of the rollout are ignored."""
    starts = touchdowns(contact) if stance else lift_offs(contact)
    ends = lift_offs(contact) if stance else touchdowns(contact)
    out = []
    for start in starts:
        later = ends[ends > start]
        if len(later):
            out.append((int(start), int(later[0])))
    return out


def body_weight(r: Rollout) -> np.ndarray:
    """Weight of each robot, m g, in N. Shape (N,)."""
    return r.mass * GRAVITY


#############################
# EXAMPLE (provided): signal + metric pair
#############################


def lin_vel_error_per_step(r: Rollout) -> np.ndarray:
    """Norm of the (vx, vy) tracking error at each step, in m/s. Shape (N, T)."""
    actual = r.base_lin_vel[..., :2]  # (N, T, 2)
    command = r.cmd[:, None, :2]  # (N, 1, 2), broadcast over time
    return np.linalg.norm(actual - command, axis=-1)


def lin_vel_error(r: Rollout) -> np.ndarray:
    """RMS (vx, vy) tracking error of each robot over its rollout, in m/s. Shape (N,)."""
    error = lin_vel_error_per_step(r)
    return np.sqrt(np.mean(error**2, axis=1))


#############################
# PER-STEP SIGNALS, shape (N, T)
#############################


def yaw_rate_error_per_step(r: Rollout) -> np.ndarray:
    """Absolute yaw rate tracking error at each step, in rad/s. Shape (N, T)."""
    actual = r.base_ang_vel[..., 2]
    command = r.cmd[:, None, 2]
    return np.abs(actual - command)


def mechanical_power(r: Rollout) -> np.ndarray:
    """Total absolute mechanical power at each step, in W. Shape (N, T)."""
    joint_power = r.joint_torque * r.joint_vel
    return np.sum(np.abs(joint_power), axis=-1)


def total_vertical_grf(r: Rollout) -> np.ndarray:
    """Total vertical GRF at each step, in body weights. Shape (N, T)."""
    vertical_forces = r.foot_grf[..., 2]
    total_force = -np.sum(vertical_forces, axis=-1)
    return total_force / body_weight(r)[:, None]


#############################
# PER-ROBOT METRICS, shape (N,)
#############################


def yaw_rate_error(r: Rollout) -> np.ndarray:
    """RMS yaw rate tracking error of each robot, in rad/s. Shape (N,)."""
    error = yaw_rate_error_per_step(r)
    return np.sqrt(np.mean(error**2, axis=1))


def cost_of_transport(r: Rollout) -> np.ndarray:
    """Mechanical cost of transport for each robot. Shape (N,)."""
    mean_power = np.mean(mechanical_power(r), axis=1)

    horizontal_speed = np.linalg.norm(
        r.base_lin_vel[..., :2], axis=-1
    )
    mean_speed = np.mean(horizontal_speed, axis=1)

    cot = np.full_like(mean_speed, np.nan, dtype=float)
    np.divide(
        mean_power,
        body_weight(r) * mean_speed,
        out=cot,
        where=mean_speed > 0.05,
    )
    return cot



def duty_factor(r: Rollout) -> np.ndarray:
    """Average fraction of time the feet are in contact. Shape (N,)."""
    return np.mean(r.foot_contact, axis=(1, 2))
    

def stride_frequency(r: Rollout) -> np.ndarray:
    """Average stride frequency of each robot, in Hz. Shape (N,)."""
    frequencies = np.full(len(r.alive), np.nan)

    for robot_id in range(len(r.alive)):
        stride_periods = []

        for foot_id in range(4):
            contact = r.foot_contact[robot_id, :, foot_id]
            events = touchdowns(contact.astype(bool))

            if len(events) >= 2:
                periods = np.diff(events) * r.dt
                stride_periods.extend(periods)

        if stride_periods:
            frequencies[robot_id] = 1.0 / np.mean(stride_periods)

    return frequencies



def stride_length(r: Rollout) -> np.ndarray:
    """Distance travelled per stride, in m. Shape (N,)."""
    frequency = stride_frequency(r)

    horizontal_speed = np.linalg.norm(
        r.base_lin_vel[..., :2], axis=-1
    )
    mean_speed = np.mean(horizontal_speed, axis=1)

    length = np.full(len(r.alive), np.nan)

    np.divide(
        mean_speed,
        frequency,
        out=length,
        where=np.isfinite(frequency) & (frequency > 0),
    )

    return length


def foot_clearance(r: Rollout) -> np.ndarray:
    """Mean maximum foot clearance during swing phases, in m. Shape (N,)."""
    clearance = np.full(len(r.alive), np.nan)

    for robot_id in range(len(r.alive)):
        swing_heights = []

        for foot_id in range(4):
            contact = r.foot_contact[robot_id, :, foot_id]

            for start, end in phases(contact, stance=False):
                heights = r.foot_height[robot_id, start:end, foot_id]

                max_clearance = np.max(heights) - FOOT_RADIUS
                swing_heights.append(max(0.0, max_clearance))

        if swing_heights:
            clearance[robot_id] = np.mean(swing_heights)

    return clearance




def peak_vertical_grf(r: Rollout) -> np.ndarray:
    """Mean peak vertical GRF during stance, in body weights. Shape (N,)."""
    peak_forces = np.full(len(r.alive), np.nan)

    for robot_id in range(len(r.alive)):
        peaks = []

        for foot_id in range(4):
            contact = r.foot_contact[robot_id, :, foot_id]

            for start, end in phases(contact, stance=True):
                # Use the same sign convention as total_vertical_grf
                vertical_force = -r.foot_grf[
                    robot_id, start:end, foot_id, 2
                ]

                peak = np.max(vertical_force)
                peaks.append(peak / body_weight(r)[robot_id])

        if peaks:
            peak_forces[robot_id] = np.mean(peaks)

    return peak_forces



def weight_support(r: Rollout) -> np.ndarray:
    """Mean vertical GRF in body weights. Shape (N,)."""
    return np.mean(total_vertical_grf(r), axis=1)



def action_rate(r: Rollout) -> np.ndarray:
    """Mean norm of action changes between steps. Shape (N,)."""
    action_changes = np.diff(r.action, axis=1)
    change_norm = np.linalg.norm(action_changes, axis=-1)
    return np.mean(change_norm, axis=1)



# TODO: add your own metrics, following the same convention (per step: (N, T),
# per robot: (N,)). For example, how would you quantify base stability?

def base_height_variation(r: Rollout) -> np.ndarray:
    """Standard deviation of base height, in m. Shape (N,)."""
    height = r.base_pos[..., 2]
    return np.std(height, axis=1)
