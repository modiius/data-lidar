"""Download the tiles and cut them into 50 m cylinders for PyTorch.

Parts adapted from torch-points3d-SiameseKPConv (marked below):
Copyright (c) 2020, Principia Labs Ltd (nicolas.chaulet@gmail.com & thomas.chaton.ai@gmail.com)
BSD licence, full text in LICENSE. Everything else: MIT, the data-lidar authors.
"""
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader, Dataset

HF_USER = "modyybiick"
REPOS = {"urb3dcd_v2": "urb3dcd-v2-1m-tiles", "klagenfurt": "klagenfurt-1m-tiles",
         "klagenfurt_voxel": "klagenfurt-voxel-tiles"}

# Labels that mean "this date-2 point was not there at date 1": the score both datasets share.
ADDED = {"urb3dcd_v2": [1, 3, 4, 6], "klagenfurt": [1], "klagenfurt_voxel": [1]}


def download(name):
    """Download a dataset (only the first time) and return the folder with Train/, Val/ and Test/."""
    from huggingface_hub import snapshot_download  # imported here so local tiles work without it
    return Path(snapshot_download(f"{HF_USER}/{REPOS[name]}", repo_type="dataset"))


# Adapted from https://github.com/IdeGelis/torch-points3d-SiameseKPConv/blob/d8f6d3b485ae37a8315b410c4a207188eb34029c/torch_points3d/datasets/change_detection/Urb3DSimulPairCylinder.py#L505-L566
# Changed: scipy instead of scikit-learn trees, kept in memory instead of saved to disk.
def load_tile(path):
    """Read a tile and add a search tree on the xy coordinates of each date."""
    tile = dict(np.load(path))
    tile["tree"] = cKDTree(tile["coord"][:, :2])
    tile["tree_t1"] = cKDTree(tile["coord_t1"][:, :2])
    return tile


# Adapted from https://github.com/IdeGelis/torch-points3d-SiameseKPConv/blob/d8f6d3b485ae37a8315b410c4a207188eb34029c/torch_points3d/core/data_transform/transforms.py#L369-L392
# and https://github.com/IdeGelis/torch-points3d-SiameseKPConv/blob/d8f6d3b485ae37a8315b410c4a207188eb34029c/torch_points3d/datasets/change_detection/pair.py#L74-L89
# Changed: both steps in one function for both dates; also returns the features and the point index.
def cut_cylinder(tile, centre, radius):
    """Return all points of both dates within `radius` of the xy `centre`, shifted to start at 0."""
    index = np.array(tile["tree"].query_ball_point(centre, radius), dtype=np.int64)
    index_t1 = np.array(tile["tree_t1"].query_ball_point(centre, radius), dtype=np.int64)
    coord, coord_t1 = tile["coord"][index], tile["coord_t1"][index_t1]
    low = np.concatenate([coord, coord_t1]).min(axis=0)  # the same shift for both keeps them aligned
    return {
        "coord": torch.from_numpy(coord - low),
        "feat": torch.ones(len(coord), 1),
        "segment": torch.from_numpy(tile["segment"][index]).long(),
        "index": torch.from_numpy(index),
        "coord_t1": torch.from_numpy(coord_t1 - low),
        "feat_t1": torch.ones(len(coord_t1), 1),
    }


# Adapted from https://github.com/IdeGelis/torch-points3d-SiameseKPConv/blob/d8f6d3b485ae37a8315b410c4a207188eb34029c/torch_points3d/datasets/change_detection/Urb3DSimulPairCylinder.py#L345-L352
# and https://github.com/IdeGelis/torch-points3d-SiameseKPConv/blob/d8f6d3b485ae37a8315b410c4a207188eb34029c/torch_points3d/datasets/change_detection/Urb3DSimulPairCylinder.py#L453-L478
# Changed: the original centres are the date-2 cloud subsampled to a 25 m 3D grid. Ours are a
# regular 2D lattice: simpler, and the published score is still reproduced.
class TestCylinders(Dataset):
    """Overlapping cylinders that cover every date-2 point of one tile (unless date 1 is empty around it)."""

    def __init__(self, path, radius=50, step=25):
        if step > radius * 2**0.5:
            raise ValueError("step must be at most radius * sqrt(2), otherwise points are missed")
        self.tile, self.radius = load_tile(path), radius
        xy = self.tile["coord"][:, :2]
        x, y = [np.arange(low, high + step, step) for low, high in zip(xy.min(axis=0), xy.max(axis=0))]
        lattice = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
        count, count_t1 = [self.tile[tree].query_ball_point(lattice, radius, return_length=True)
                           for tree in ("tree", "tree_t1")]
        self.centres = lattice[(count > 0) & (count_t1 > 0)]

    def __len__(self):
        return len(self.centres)

    def __getitem__(self, i):
        return cut_cylinder(self.tile, self.centres[i], self.radius)


# Adapted from https://github.com/IdeGelis/torch-points3d-SiameseKPConv/blob/d8f6d3b485ae37a8315b410c4a207188eb34029c/torch_points3d/datasets/change_detection/Urb3DSimulPairCylinder.py#L331-L362
# and https://github.com/IdeGelis/torch-points3d-SiameseKPConv/blob/d8f6d3b485ae37a8315b410c4a207188eb34029c/torch_points3d/datasets/change_detection/Urb3DSimulPairCylinder.py#L480-L503
# Changed: random numbers from torch, no data augmentation, skips points without a label.
class TrainCylinders(Dataset):
    """Random cylinders from a folder of tiles; rare classes are drawn more often.

    Every epoch and every DataLoader worker gets new cylinders. Call torch.manual_seed first to repeat a run.
    """

    def __init__(self, folder, samples=6000, radius=50):
        # imported here because "python -m data_lidar.prepare" would otherwise load prepare twice
        from .prepare import grid_subsample
        self.samples, self.radius = samples, radius
        self.tiles = [load_tile(path) for path in sorted(Path(folder).glob("*.npz"))]
        candidates = []
        for number, tile in enumerate(self.tiles):
            known = tile["segment"] >= 0
            points = tile["coord"][known], tile["segment"][known]
            xyz, label = grid_subsample([points], radius / 10, len(tile["label_names"]))
            candidates.append(np.column_stack([xyz[:, :2], label, np.full(len(xyz), number)]))
        self.candidates = np.concatenate(candidates)  # columns: x, y, label, tile number
        self.classes, count = np.unique(self.candidates[:, 2], return_counts=True)
        self.class_weights = torch.from_numpy(np.sqrt(count.mean() / count))

    def __len__(self):
        return self.samples

    def __getitem__(self, i):
        if i >= self.samples:
            raise IndexError  # ends a plain "for sample in train" loop; otherwise i is not used
        label = self.classes[torch.multinomial(self.class_weights, 1).item()]
        candidates = self.candidates[self.candidates[:, 2] == label]
        x, y, _, number = candidates[torch.randint(len(candidates), (1,)).item()]
        return cut_cylinder(self.tiles[int(number)], (x, y), self.radius)


def collate(samples):
    """Join samples into one batch (Pointcept convention): `offset` says where each sample ends."""
    batch = {key: torch.cat([sample[key] for sample in samples]) for key in samples[0]}
    batch["offset"] = torch.tensor([len(sample["coord"]) for sample in samples]).cumsum(0)
    batch["offset_t1"] = torch.tensor([len(sample["coord_t1"]) for sample in samples]).cumsum(0)
    return batch


# Adapted from https://github.com/IdeGelis/torch-points3d-SiameseKPConv/blob/d8f6d3b485ae37a8315b410c4a207188eb34029c/torch_points3d/metrics/urb3DCD_tracker.py#L60-L82
# and https://github.com/IdeGelis/torch-points3d-SiameseKPConv/blob/d8f6d3b485ae37a8315b410c4a207188eb34029c/torch_points3d/metrics/urb3DCD_tracker.py#L98-L101
# Changed: a plain function; applies log_softmax itself, so the model can return raw scores.
@torch.no_grad()
def predict(
    model: torch.nn.Module,
    test: TestCylinders,
    n_classes: int,
    batch_size: int = 4,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Predict one label for every date-2 point of a tile.

    The test cylinders overlap, so the model sees most points several times. Its log-probabilities are added up per
    point, and the label with the highest sum wins.

    Args:
        model: Called as ``model(batch)`` with a batch from `collate`. Must return one row of scores per date-2 point,
            in the order of ``batch["coord"]``: a tensor of shape (N, n_classes), raw scores or log-probabilities.
            It is moved to `device` and left in evaluation mode, so call ``model.train()`` before training on.
        test: The cylinders of one tile.
        n_classes: Number of labels the model predicts. This depends on the data it was trained on, not on the tile:
            7 for a model trained on Urb3DCD, also when it is tested on Klagenfurt.
        batch_size: Number of cylinders per batch. Affects speed and memory, not the result.
        device: Where the model runs, for example "cuda".

    Returns:
        The predicted labels on the CPU: int64, shape (number of date-2 points in the tile,), in the same order as
        ``test.tile["segment"]``. A point that is in no cylinder (no date-1 points around it) gets label 0.

    Raises:
        ValueError: If the model returns a tensor of the wrong shape.

    Example:
        >>> test = TestCylinders(root / "Test" / "LyonS.npz")
        >>> prediction = predict(model, test, n_classes=7, device="cuda")
        >>> accuracy = (prediction.numpy() == test.tile["segment"]).mean()
    """
    model.to(device).eval()
    votes = torch.zeros(len(test.tile["coord"]), n_classes)
    for batch in DataLoader(test, batch_size=batch_size, collate_fn=collate):
        scores = model({key: value.to(device) for key, value in batch.items()})
        if scores.shape != (len(batch["coord"]), n_classes):
            raise ValueError(f"the model returned shape {tuple(scores.shape)}, "
                             f"expected {(len(batch['coord']), n_classes)}: one row per date-2 point")
        votes.index_add_(0, batch["index"], scores.log_softmax(dim=1).cpu())
    return votes.argmax(dim=1)
