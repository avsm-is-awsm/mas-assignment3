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
    Resolve map name and return the path to the correct PNG. Can be used with or without .png suffix. \\
    Note that the name is case sensitive - all IR-Sim maps are lowercase, double check for local maps. \\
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
    mdownsample: int = 1,
    robot_radius: float = 0.30,
    safety_margin: float = 0.10,
) -> MapSpec:
    """
    Loads the specified map and creates a MapSpec object for it. \\
    Note that the name is case sensitive - all IR-Sim maps are lowercase, double check for local maps, \\
    Possible names: \\
         - cave \\
         - hm3d_1 to hm3d_9 \\
         - empty \\
         - name of local png

    :param str map_name: The name of the map png
    :param float world_width: The simulation world width in meters
    :param float world_height: The simulation world height in meters
    :param int mdownsample: A downsampling factor for the png - increase to speed up simulation speed, lower for accuracy
    :param float robot_radius: The simulation robot radius in meters
    :param float safety_margin: A margin to ensure no robots start on top of each other or an obstacle 
    
    """

    map_png_path = resolve_map_source(map_name)

    # create empty map
    if map_png_path is None:
        map = np.zeros((500, 500), dtype=np.float64)         # no obstacles
    
    # load the map using irsim's function - formats correctly for MapSpec
    else:
        map = resolve_obstacle_map(str(map_png_path))   # (nx, ny), 0–100
        map = map > 50                                  # values over 50 is an obstacle

    # fill enclosed obstacle interiors, then conservatively downsample (block-max)
    map = ndimage.binary_fill_holes(map)
    if mdownsample > 1:
        trim_x = (map.shape[0] // mdownsample) * mdownsample
        trim_y = (map.shape[1] // mdownsample) * mdownsample
        map = (
            map[:trim_x, :trim_y]
            .reshape(trim_x // mdownsample, mdownsample, trim_y // mdownsample, mdownsample)
            .any(axis=(1, 3))
        )

    # enclose the arena with a 1-cell border wall so robots cannot exit [0, W] x [0, H]
    map[0, :] = True
    map[-1, :] = True
    map[:, 0] = True
    map[:, -1] = True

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
    pad = max(rx, ry, 1)
    map_padded = np.pad(map, pad, constant_values=True)
    map_inflated = ndimage.binary_dilation(map_padded, structure=SE_robot)[pad:-pad, pad:-pad]

    # extract features
    labels, n_regions = ndimage.label(~map_inflated)    # label connected free regions.
    if n_regions == 0:
        raise ValueError(f"Map '{map_name}' has no free space left after inflation")
    sizes = np.bincount(labels.ravel())                 # count obstacle and free space pixels 
    sizes[0] = 0                                        # label 0 = obstacles, ignore
    free_spawn_mask = labels == sizes.argmax()          # get the index' of the largest free area

    return MapSpec(
        name = map_name,
        width = world_width,
        height = world_height,
        grid_map = map.astype(np.float64) * 100,    # map is binary
        free_spawn_mask = free_spawn_mask,
        cell_size = cell_size,
    )


def sample_free_positions(
    map_spec: MapSpec,
    num_positions: int,
    min_separation: float,
    rng: np.random.Generator,
    max_attempts: int = 5000,
) -> np.ndarray:
    """
    Create an array of possible starting positions

    :param MatpSpec map_spec: The map specification created by _load_occupancy_map_
    :param int num_positions: The number of needed starting positions 
    :param float min_seperation: The minimum distance between starting positions
    :param np.random.Generator rng: The generator responsible for selecting random starting positions
    :param int max_attempts: The maximum number of attempts, if reached _num_positions_ starting positions could not be found 
    """

    free_cells = np.argwhere(map_spec.free_spawn_mask)          # create list of free (x,y) points    
    if len(free_cells) == 0:
        raise ValueError("free_spawn_mask has no free cells")

    cell = np.asarray(map_spec.cell_size)
    offset = np.asarray(map_spec.offset)

    chosen: list[np.ndarray] = []
    for _ in range(max_attempts):
        i, j = free_cells[rng.integers(len(free_cells))]      # random free cell
        point = offset + (np.array([i, j]) + 0.5) * cell      # cell centre in metres

        # add point if it has minimum seperation to other objects
        if all(np.linalg.norm(point - p) >= min_separation for p in chosen):
            chosen.append(point)
            if len(chosen) == num_positions:
                return np.array(chosen)

    raise RuntimeError(
        f"Only placed {len(chosen)}/{num_positions} points with separation {min_separation} m "
        f"after {max_attempts} attempts"
    )


if __name__ == "__main__":
    """
    Test functions during development - then copy into pytest
    """

    world_width = 20.0
    world_height = 20.0
    mdownsample = 5
    spawn_positions = 18

    map_spec = load_occupancy_map("cave", world_width= world_width, world_height=world_height, mdownsample=mdownsample)

    # shapes and types match the contract
    assert map_spec.grid_map.shape == (100, 100)
    assert map_spec.free_spawn_mask.shape == map_spec.grid_map.shape
    assert map_spec.free_spawn_mask.dtype == bool
    assert map_spec.cell_size == (0.2, 0.2)

    # spawn region is one connected piece and never touches an obstacle
    _, n_regions = ndimage.label(map_spec.free_spawn_mask)
    
    assert n_regions == 1
    assert not (map_spec.free_spawn_mask & (map_spec.grid_map > 50)).any()

    rng = np.random.default_rng(42)
    spawn_points = sample_free_positions(map_spec, num_positions=spawn_positions, min_separation=1.0, rng=rng)

    assert spawn_points.shape == (spawn_positions, 2)

    idx = ((spawn_points - np.asarray(map_spec.offset)) / np.asarray(map_spec.cell_size)).astype(int)
    assert map_spec.free_spawn_mask[idx[:, 0], idx[:, 1]].all()

    x0, y0 = map_spec.offset
    extent = (x0, x0 + map_spec.width, y0, y0 + map_spec.height)   # (left, right, bottom, top) in metres

    dists = np.linalg.norm(spawn_points[:, None] - spawn_points[None, :], axis=-1)
    np.fill_diagonal(dists, np.inf)
    assert dists.min() >= 1.0

    plt.plot(figsize=(6, 6))
    plt.imshow(map_spec.grid_map.T > 50, origin="lower", cmap="binary", extent=extent)
    plt.imshow(np.ma.masked_where(map_spec.free_spawn_mask, np.ones_like(map_spec.grid_map)).T,
              origin="lower", cmap="binary", vmin=0, vmax=1, extent=extent)
    plt.scatter(spawn_points[:, 0], spawn_points[:, 1], c="tab:blue", s=30, zorder=3)

    # draw the robot footprint around each point to check clearance
    ax = plt.gca()
    for x, y in spawn_points:
        ax.add_patch(plt.Circle((x, y), 0.3, fill=False, color="tab:blue"))

    plt.xlabel("x [m]")
    plt.ylabel("y [m]")
    plt.title(f"{map_spec.name}: obstacles (black), spawns (blue)")
    plt.savefig(Path(__file__).parent / "map_check.png", dpi=150, bbox_inches="tight")
