"""Map loading, hole-filling, and safe spawn sampling."""

from __future__ import annotations

import os
from pathlib import Path

import irsim
from irsim.world.map import resolve_obstacle_map

import numpy as np
import imageio.v3 as iio

from scipy import ndimage

import matplotlib.pyplot as plt

from contract.types import MapSpec


def resolve_map_source(map_name: str = 'cave') -> Path | None:
    """
    Resolve map name and return the path to the correct PNG. Can be used with or without .png suffix \\
    Note that the name is case sensitive - all IR-Sim maps are lowercase, double check for local maps \\
    Possible default IR-Sim names: \\
         - cave \\
         - hm3d_1 to hm3d_9 \\
         - empty \\
         - name of local png
        
    :param str map_name: The name of the desied map
    :return path: The path to the chosen map
    """

    # return now if the map should be empty
    if map_name == 'empty':
        return None

    # add png appendix
    map_name_png = map_name if map_name.endswith('.png') else f"{map_name}.png"

    # get local maps 
    local_maps_dir = Path(__file__).parent / 'maps'
    local_maps = [map for map in os.listdir(local_maps_dir) if map.endswith('.png')]

    # get irsim maps
    irsim_maps_dir = Path(irsim.__file__).parent / 'world' / 'map'      # this folder contains cave.png
    irsim_hm3d_maps_dir = irsim_maps_dir / 'binary_map_generator_hm3d'
    irsim_hm3d_maps = [map for map in os.listdir(irsim_hm3d_maps_dir) if map.endswith('.png')]

    # check local maps first
    if map_name_png in local_maps:
        return local_maps_dir / map_name_png

    # then check irsim maps
    if map_name_png == 'cave.png':
        return irsim_maps_dir / 'cave.png'
    elif map_name_png in irsim_hm3d_maps:
        return irsim_hm3d_maps_dir / map_name_png

    # collect for error message
    all_irsim_maps = irsim_hm3d_maps
    all_irsim_maps.append('cave.png')
    all_irsim_maps.sort()

    # if the file has not been found yet it does not exist
    raise FileNotFoundError(
        f"ERROR LOADING THE MAP\n"
        f"The map '{map_name}' could not be found!\n"
        f"Possible local maps: {local_maps}\n"
        f"Possible IR-Sim maps: {all_irsim_maps}"
    )


def load_occupancy_map(
    map_name: str,
    world_width: float,
    world_height: float,
    mdownsample: int = 5,
    robot_radius: float = 0.30,
    safety_margin: float = 0.10,
) -> MapSpec:
    """Load PNG map, downsample, fill obstacle holes, and extract largest free region."""

    map_png_path = resolve_map_source(map_name)

    # create empty map
    if map_png_path is None:
        map = np.zeros((500, 500), dtype=np.float64)         # no obstacles
    
    # load the map using irsim's function - formats correctly for MapSpec
    else:
        map = resolve_obstacle_map(str(map_png_path))   # (nx, ny), 0–100
        map = map > 50                                  # values over 50 is an obstacle

    # fill in obstacles and downsample
    map = ndimage.binary_fill_holes(map)
    map = map[::mdownsample, ::mdownsample]  

    # calculate the cell size
    nx, ny = map.shape
    cell_size = (world_width / nx, world_height / ny)

    # create a structuring element the size of the robot plus margin
    robot_inflated = robot_radius + safety_margin
    rx = int(np.ceil(robot_inflated / cell_size[0]))
    ry = int(np.ceil(robot_inflated / cell_size[1]))
    ix, iy = np.ogrid[-rx:rx + 1, -ry:ry + 1]                               # create mesh the size if the robot, extract as 1 column and 1 row
    SE_robot = (ix / max(rx, 1)) ** 2 + (iy / max(ry, 1)) ** 2 <= 1.0       # equation for an ellipse (circle when rx == ry)

    # dilation increases size of all obstacles
    # using the structuring element the shape of the robot ensures space to start robot
    map_padded = np.pad(map, 1, constant_values=True)
    map_inflated = ndimage.binary_dilation(map_padded, structure=SE_robot)[1:-1, 1:-1]

    # extract features
    labels, n_regions = ndimage.label(~map_inflated)    # label connected free regions.
    if n_regions == 0:
        raise ValueError(f"Map '{map_name}' has no free space left after inflation")
    sizes = np.bincount(labels.ravel())                 # count obstacle and free space pixels 
    sizes[0] = 0                                        # label 0 = obstacles, ignore
    free_spawn_mask = labels == sizes.argmax()          # get the index' of the largest free area

    # debug - sanity check (irsim flips rows and columns, flip back normal)
    plt.imshow(map.T, origin="lower", cmap="binary")
    plt.savefig(Path(__file__).parent / "map_check.png", dpi=150, bbox_inches="tight")

    return MapSpec(
        name=map_name,
        width=world_width,
        height=world_height,
        grid_map=map,
        free_spawn_mask=free_spawn_mask,
        cell_size=cell_size,
    )


def sample_free_positions(
    map_spec: MapSpec,
    count: int,
    min_separation: float,
    rng: np.random.Generator,
    max_attempts: int = 5000,
) -> np.ndarray:
    """Sample `count` (x, y) coordinates inside `map_spec.free_spawn_mask`."""
    raise NotImplementedError



if __name__ == "__main__":
    """
    Test functions during development
    """

    load_occupancy_map(
        map_name = "cave",  # calls resolve_map_source
        world_width = 100,
        world_height = 100,
        mdownsample = 5,
        robot_radius = 0.3,
        safety_margin = 0.10
    )