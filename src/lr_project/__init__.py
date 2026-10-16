import os
from lr_project.utils import is_gnoto

if is_gnoto():
    # This has to happen BEFORE mjlab imports!
    os.environ["MUJOCO_GL"] = "disable"
