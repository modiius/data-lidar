"""Turn the two raw zips into tiles with the same format.

python -m data_lidar.prepare Urb3DCD_V2.zip Klagenfurt.zip OUT

Parts adapted from torch-points3d-SiameseKPConv (marked below):
Copyright (c) 2020, Principia Labs Ltd (nicolas.chaulet@gmail.com & thomas.chaton.ai@gmail.com)
BSD licence, full text in LICENSE. Everything else: MIT, the data-lidar authors.
"""
import sys
import zipfile
from pathlib import Path

import numpy as np

GRID_SIZE = 1.0  # metres
URB3DCD_LABELS = ["unchanged", "new building", "demolition", "new vegetation",
                  "vegetation growth", "missing vegetation", "mobile objects"]
KLAGENFURT_LABELS = ["unchanged", "changed"]
PLY_TYPES = {"char": "i1", "uchar": "u1", "int": "i4", "float": "f4", "double": "f8"}


# Adapted from https://github.com/IdeGelis/torch-points3d-SiameseKPConv/blob/d8f6d3b485ae37a8315b410c4a207188eb34029c/torch_points3d/datasets/change_detection/Urb3DSimulPairCylinder.py#L191-L202
# Changed: numpy instead of plyfile, reads from inside the zip, and in chunks.
def read_ply(zip_file, path, label_field, chunk=3_000_000):
    """Yield (xyz, labels) for `chunk` points at a time from a binary PLY file inside a zip."""
    with zip_file.open(path) as file:
        fields = []
        for line in iter(file.readline, b"end_header\n"):
            words = line.decode().split()
            if words[0] == "format":
                byte_order = ">" if words[1] == "binary_big_endian" else "<"
            elif words[0] == "element":
                n_points = int(words[2])
            elif words[0] == "property":
                fields.append((words[2], byte_order + PLY_TYPES[words[1]]))
        dtype = np.dtype(fields)
        for start in range(0, n_points, chunk):
            n = min(chunk, n_points - start)
            points = np.frombuffer(file.read(n * dtype.itemsize), dtype, count=n)
            xyz = np.stack([points["x"], points["y"], points["z"]], axis=1)
            yield xyz, points[label_field].astype(int)


def merge_voxels(voxel, xyz_sum, label_counts):
    """Merge the rows that have the same voxel number by adding them up; the result is sorted by voxel."""
    voxel, row = np.unique(voxel, return_inverse=True)

    def add_up(table):
        return np.stack([np.bincount(row, weights=column) for column in table.T], axis=1)

    return voxel, add_up(xyz_sum), add_up(label_counts)


# Adapted from https://github.com/IdeGelis/torch-points3d-SiameseKPConv/blob/d8f6d3b485ae37a8315b410c4a207188eb34029c/torch_points3d/core/data_transform/grid_transform.py#L113-L129
# and https://github.com/IdeGelis/torch-points3d-SiameseKPConv/blob/d8f6d3b485ae37a8315b410c4a207188eb34029c/torch_points3d/core/data_transform/grid_transform.py#L65-L78
# Changed: numpy instead of torch, float64 instead of float32, works on chunks, output sorted by voxel.
def grid_subsample(chunks, size, n_labels):
    """Keep one point per voxel of `size` metres: the mean position and the most common label.

    `chunks` is an iterable of (xyz, labels), so the cloud does not have to fit in memory.
    Labels must be 0 to n_labels - 1.
    """
    total = None
    for xyz, labels in chunks:
        xyz = xyz.astype(np.float64)
        if total is None:
            offset = np.floor(xyz.min(axis=0))  # small numbers keep the sums exact enough
        x, y, z = np.round(xyz / size).astype(np.int64).T
        # one number per voxel that sorts by x, then y, then z (unique for |y| < 2**23 and |z| < 2**15)
        voxel = x * 2**40 + y * 2**16 + z
        one_hot = np.eye(n_labels)[labels]  # a 1 in the column of the label, so adding up counts the labels
        part = merge_voxels(voxel, xyz - offset, one_hot)
        if total is None:
            total = part
        else:
            total = merge_voxels(*[np.concatenate(pair) for pair in zip(total, part)])
    _, xyz_sum, label_counts = total
    n_points = label_counts.sum(axis=1, keepdims=True)
    return offset + xyz_sum / n_points, label_counts.argmax(axis=1)


def density(xyz):
    """Points per square metre, counting only the 5 m cells that contain points."""
    cells = np.unique(np.floor(xyz[:, :2] / 5), axis=0)
    return len(xyz) / (len(cells) * 25)


def thin_voxel(xyz, labels, target, n_labels, low=GRID_SIZE, high=4 * GRID_SIZE, tolerance=0.005):
    """Grid-subsample again with the voxel size that gives `target` points per m² (see `density`).

    Unlike random thinning, this keeps the points evenly spaced, as in a simulated scan. The size is
    found by bisection: larger voxels, fewer points. Returns (xyz, labels, voxel size).
    """
    for _ in range(30):
        size = (low + high) / 2
        thin_xyz, thin_labels = grid_subsample([(xyz, labels)], size, n_labels)
        ratio = density(thin_xyz) / target
        if abs(ratio - 1) < tolerance:
            break
        low, high = (size, high) if ratio > 1 else (low, size)
    return thin_xyz, thin_labels, size


def save_tile(path, date1, date2, label_names, **extra):
    """Save one pair of clouds, each given as (xyz, labels), as an .npz tile. `extra` arrays are saved too."""
    (xyz1, labels1), (xyz2, labels2) = date1, date2
    # float32 is only precise for small numbers, so store metres from a shared origin
    origin = np.floor(np.minimum(xyz1.min(axis=0), xyz2.min(axis=0)))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        coord=(xyz2 - origin).astype(np.float32), segment=labels2.astype(np.int8),
        coord_t1=(xyz1 - origin).astype(np.float32), segment_t1=labels1.astype(np.int8),
        origin=origin, label_names=label_names, grid_size=GRID_SIZE, **extra)
    print(path, len(xyz1), len(xyz2), flush=True)


def build_urb3dcd(zip_path, out):
    """Build one tile per Urb3DCD-V2 scene (low-density LiDAR version), with the original splits."""
    with zipfile.ZipFile(zip_path) as zip_file:
        for path in zip_file.namelist():
            if "/1-Lidar05/" in path and path.endswith("pointCloud0.ply"):
                split, scene = path.split("/")[-3:-1]
                clouds = []
                for number in (0, 1):  # date 1, date 2
                    chunks = read_ply(zip_file, path.replace("Cloud0", f"Cloud{number}"), "label_ch")
                    clouds.append(grid_subsample(chunks, GRID_SIZE, len(URB3DCD_LABELS)))
                (xyz1, _), date2 = clouds
                date1 = xyz1, np.full(len(xyz1), -1)  # date 1 is not annotated
                save_tile(out / split / f"{scene}.npz", date1, date2, URB3DCD_LABELS)


def read_klagenfurt(zip_path):
    """Return [(xyz, labels) of date 1, (xyz, labels) of date 2] on the 1 m grid. Slow: about 700 M points."""
    with zipfile.ZipFile(zip_path) as zip_file:
        return [grid_subsample(read_ply(zip_file, f"Klagenfurt/pair01/pointCloud{number}.ply", "cd_type"),
                               GRID_SIZE, len(KLAGENFURT_LABELS)) for number in (0, 1)]


def build_klagenfurt(zip_path, out, urb3dcd, thinning="random", grid=None):
    """Build the Klagenfurt tiles, thinned to the point density of the Urb3DCD test tiles in `urb3dcd`.

    thinning: "random" keeps each point with the same chance (the published klagenfurt-1m-tiles);
        "voxel" grid-subsamples again with a larger voxel, so the points stay evenly spaced.
    grid: the result of `read_klagenfurt`, to build both versions from one reading of the zip.
    """
    urb_tiles = [np.load(path) for path in (urb3dcd / "Test").glob("*.npz")]
    rng = np.random.default_rng(0)
    dates, extra = [], {}
    for (xyz, labels), coord in zip(grid or read_klagenfurt(zip_path), ["coord_t1", "coord"]):
        target = np.mean([density(tile[coord]) for tile in urb_tiles])
        if thinning == "random":
            keep = rng.random(len(xyz)) < target / density(xyz)
            dates.append((xyz[keep], labels[keep]))
        elif thinning == "voxel":
            xyz, labels, size = thin_voxel(xyz, labels, target, len(KLAGENFURT_LABELS))
            dates.append((xyz, labels))
            extra.setdefault("voxel_size", []).append(size)  # date 1, date 2
            print(f"{coord}: voxel size {size:.3f} m, {len(xyz):,} points", flush=True)
        else:
            raise ValueError(f"thinning must be 'random' or 'voxel', not {thinning!r}")
    if extra:
        extra = {"thinning": thinning, "voxel_size": np.array(extra["voxel_size"])}

    # Tiles of 1036 x 758 m, the size of an Urb3DCD test tile. West is for tuning, the rest for testing.
    for column, column_name in [(-1, "west"), (0, "centre"), (1, "east")]:
        for row, row_name in [(0, "north"), (1, "middle"), (2, "south")]:
            tile = []
            for xyz, labels in dates:
                inside = ((np.floor((xyz[:, 0] - 1374) / 1036) == column)
                          & (np.floor((1608 - xyz[:, 1]) / 758) == row))
                tile.append((xyz[inside], labels[inside]))
            if min(len(xyz) for xyz, _ in tile) >= 10_000:  # skip tiles at the edge with little data
                split = "Val" if column_name == "west" else "Test"
                save_tile(out / split / f"{column_name}_{row_name}.npz", *tile, KLAGENFURT_LABELS, **extra)


if __name__ == "__main__":
    urb3dcd_zip, klagenfurt_zip, out = map(Path, sys.argv[1:])
    build_urb3dcd(urb3dcd_zip, out / "urb3dcd_v2")
    grid = read_klagenfurt(klagenfurt_zip)  # read the big zip once for both versions
    build_klagenfurt(klagenfurt_zip, out / "klagenfurt", out / "urb3dcd_v2", "random", grid)
    build_klagenfurt(klagenfurt_zip, out / "klagenfurt_voxel", out / "urb3dcd_v2", "voxel", grid)
