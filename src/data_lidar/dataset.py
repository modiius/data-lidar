"""Download the tiles and cut them into 50 m cylinders for PyTorch.

Parts adapted from torch-points3d-SiameseKPConv (marked below):
Copyright (c) 2020, Principia Labs Ltd (nicolas.chaulet@gmail.com & thomas.chaton.ai@gmail.com)
BSD licence, full text in LICENSE. Everything else: MIT, the data-lidar authors.
"""
import math
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader, Dataset

HF_USER = "modyybiick"
REPOS = {"urb3dcd_v2": "urb3dcd-v2-1m-tiles", "klagenfurt": "klagenfurt-1m-tiles"}

# Labels that mean "this date-2 point was not there at date 1": the score both datasets share.
ADDED = {"urb3dcd_v2": [1, 3, 4, 6], "klagenfurt": [1]}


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
    both = np.concatenate([coord, coord_t1])
    low = both.min(axis=0) if len(both) > 0 else np.zeros(3, dtype=np.float32)  # same shift keeps dates aligned
    return {
        "coord": torch.from_numpy((coord - low).astype(np.float32)),
        "feat": torch.ones(len(coord), 1),
        "segment": torch.from_numpy(tile["segment"][index]).long(),
        "index": torch.from_numpy(index),
        "coord_t1": torch.from_numpy((coord_t1 - low).astype(np.float32)),
        "feat_t1": torch.ones(len(coord_t1), 1),
    }


def augment_cylinder(
    sample,
    random_z_rotation=True,
    random_flip=True,
    scale_range=(0.95, 1.05),
    jitter_std=0.01,
    jitter_clip=0.05,
    point_dropout=0.05,
    min_points=16,
):
    """Apply paired geometric & point-level augmentations to one cylinder sample using torch RNG."""
    p2 = sample["coord"].clone()
    p1 = sample["coord_t1"].clone()
    seg = sample["segment"]
    idx = sample["index"]

    if random_z_rotation:
        angle = float(torch.rand(1).item()) * (2.0 * math.pi)
        ca, sa = math.cos(angle), math.sin(angle)
        rot = torch.tensor([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=p2.dtype)
        if len(p2) > 0:
            p2 = p2 @ rot.T
        if len(p1) > 0:
            p1 = p1 @ rot.T

    if random_flip:
        if torch.rand(1).item() < 0.5:
            p2[:, 0] = -p2[:, 0]
            p1[:, 0] = -p1[:, 0]
        if torch.rand(1).item() < 0.5:
            p2[:, 1] = -p2[:, 1]
            p1[:, 1] = -p1[:, 1]

    if scale_range is not None and scale_range[0] < scale_range[1]:
        s = float(scale_range[0]) + float(torch.rand(1).item()) * float(scale_range[1] - scale_range[0])
        p2 = p2 * s
        p1 = p1 * s

    # Re-normalise jointly so both dates stay aligned and start at 0 (safe when date 1 is empty)
    both = torch.cat([p2, p1], dim=0)
    if len(both) > 0:
        low = both.min(dim=0).values
        if len(p2) > 0:
            p2 = p2 - low
        if len(p1) > 0:
            p1 = p1 - low

    if jitter_std > 0:
        if len(p1) > 0:
            p1 = p1 + (torch.randn_like(p1) * jitter_std).clamp(-jitter_clip, jitter_clip)
        if len(p2) > 0:
            p2 = p2 + (torch.randn_like(p2) * jitter_std).clamp(-jitter_clip, jitter_clip)

    if point_dropout > 0:
        keep = 1.0 - float(torch.rand(1).item()) * float(point_dropout)
        floor_pts = max(int(min_points), 1)
        if len(p1) > floor_pts:
            m1 = torch.rand(len(p1)) < keep
            if int(m1.sum().item()) >= floor_pts:
                p1 = p1[m1]
        if len(p2) > floor_pts:
            m2 = torch.rand(len(p2)) < keep
            if int(m2.sum().item()) >= floor_pts:
                p2 = p2[m2]
                seg = seg[m2]
                idx = idx[m2]

    return {
        "coord": p2,
        "feat": torch.ones(len(p2), 1),
        "segment": seg,
        "index": idx,
        "coord_t1": p1,
        "feat_t1": torch.ones(len(p1), 1),
    }


# Adapted from https://github.com/IdeGelis/torch-points3d-SiameseKPConv/blob/d8f6d3b485ae37a8315b410c4a207188eb34029c/torch_points3d/datasets/change_detection/Urb3DSimulPairCylinder.py#L345-L352
# and https://github.com/IdeGelis/torch-points3d-SiameseKPConv/blob/d8f6d3b485ae37a8315b410c4a207188eb34029c/torch_points3d/datasets/change_detection/Urb3DSimulPairCylinder.py#L453-L478
# Changed: the original centres are the date-2 cloud subsampled to a 25 m 3D grid. Ours default to a
# regular 2D lattice (simpler, reproduces published score), with optional centre_mode="iris" for exact parity.
class TestCylinders(Dataset):
    """Overlapping cylinders that cover every date-2 point of one tile (unless date 1 is empty around it)."""

    def __init__(self, path, radius=50, step=25, centre_mode="lattice"):
        if step > radius * 2**0.5:
            raise ValueError("step must be at most radius * sqrt(2), otherwise points are missed")
        self.tile, self.radius = load_tile(path), radius
        if centre_mode == "iris":
            from .prepare import grid_subsample
            pts = (self.tile["coord"], np.zeros(len(self.tile["coord"]), dtype=int))
            centres_3d, _ = grid_subsample([pts], step, 1)
            candidates = centres_3d[:, :2]
        elif centre_mode == "lattice":
            xy = self.tile["coord"][:, :2]
            x, y = [np.arange(low, high + step, step) for low, high in zip(xy.min(axis=0), xy.max(axis=0))]
            candidates = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
        else:
            raise ValueError(f"unknown centre_mode={centre_mode!r}; expected 'lattice' or 'iris'")
        count, count_t1 = [self.tile[tree].query_ball_point(candidates, radius, return_length=True)
                           for tree in ("tree", "tree_t1")]
        self.centres = candidates[(count > 0) & (count_t1 > 0)]

    def __len__(self):
        return len(self.centres)

    def __getitem__(self, i):
        return cut_cylinder(self.tile, self.centres[i], self.radius)


# Adapted from https://github.com/IdeGelis/torch-points3d-SiameseKPConv/blob/d8f6d3b485ae37a8315b410c4a207188eb34029c/torch_points3d/datasets/change_detection/Urb3DSimulPairCylinder.py#L331-L362
# and https://github.com/IdeGelis/torch-points3d-SiameseKPConv/blob/d8f6d3b485ae37a8315b410c4a207188eb34029c/torch_points3d/datasets/change_detection/Urb3DSimulPairCylinder.py#L480-L503
# Changed: random numbers from torch, optional data augmentation & center jitter, skips points without a label.
class TrainCylinders(Dataset):
    """Random cylinders from a folder of tiles; rare classes are drawn more often.

    Every epoch and every DataLoader worker gets new cylinders. Call torch.manual_seed first to repeat a run.
    """

    def __init__(
        self,
        folder,
        samples=6000,
        radius=50,
        class_balanced=True,
        center_jitter=0.0,
        min_points=0,
        augment=False,
        random_z_rotation=True,
        random_flip=True,
        scale_range=(0.95, 1.05),
        jitter_std=0.01,
        jitter_clip=0.05,
        point_dropout=0.05,
    ):
        # imported here because "python -m data_lidar.prepare" would otherwise load prepare twice
        from .prepare import grid_subsample
        self.samples, self.radius = samples, radius
        self.class_balanced = class_balanced
        self.center_jitter = float(center_jitter)
        self.min_points = int(min_points)
        self.augment = augment
        self.random_z_rotation = random_z_rotation
        self.random_flip = random_flip
        self.scale_range = scale_range
        self.jitter_std = float(jitter_std)
        self.jitter_clip = float(jitter_clip)
        self.point_dropout = float(point_dropout)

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
        self.class_candidates = {cls: self.candidates[self.candidates[:, 2] == cls] for cls in self.classes}

    def loss_weights(self, num_classes=None):
        """Return Iris sqrt(mean/count) CrossEntropyLoss weights normalized to mean 1.0 over present classes."""
        n = int(num_classes) if num_classes is not None else len(self.tiles[0]["label_names"])
        weights = torch.ones(n, dtype=torch.float32)
        if len(self.classes) > 0:
            probs = self.class_weights / self.class_weights.sum().clamp(min=1e-12)
            norm_w = (probs * len(self.classes)).to(torch.float32)
            for cls, w in zip(self.classes.astype(int), norm_w):
                if 0 <= cls < n:
                    weights[cls] = w
        return weights

    def __len__(self):
        return self.samples

    def __getitem__(self, i):
        if i >= self.samples:
            raise IndexError  # ends a plain "for sample in train" loop; otherwise i is not used
        max_attempts = 15 if (self.min_points > 0 or self.center_jitter > 0) else 1
        min_t2 = max(self.min_points, 1) if max_attempts > 1 else 0
        sample = None
        for _ in range(max_attempts):
            if self.class_balanced:
                label = self.classes[torch.multinomial(self.class_weights, 1).item()]
                candidates = self.class_candidates[label]
                x, y, _, number = candidates[torch.randint(len(candidates), (1,)).item()]
            else:
                x, y, _, number = self.candidates[torch.randint(len(self.candidates), (1,)).item()]
            if self.center_jitter > 0:
                dx, dy = ((torch.rand(2) * 2.0 - 1.0) * self.center_jitter).tolist()
                x, y = x + dx, y + dy
            sample = cut_cylinder(self.tiles[int(number)], (x, y), self.radius)
            if len(sample["coord"]) >= min_t2 and len(sample["coord_t1"]) >= self.min_points:
                break
        if self.augment:
            sample = augment_cylinder(
                sample,
                random_z_rotation=self.random_z_rotation,
                random_flip=self.random_flip,
                scale_range=self.scale_range,
                jitter_std=self.jitter_std,
                jitter_clip=self.jitter_clip,
                point_dropout=self.point_dropout,
                min_points=self.min_points,
            )
        return sample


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
    return_scores: bool = False,
    num_workers: int = 0,
):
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
        return_scores: If True, return ``(prediction, mean_log_probs, counts)`` where ``mean_log_probs`` has shape
            ``(N_tile, n_classes)`` and ``counts`` is the number of overlapping cylinder votes per point.
        num_workers: Number of DataLoader worker processes.

    Returns:
        The predicted labels on the CPU: int64, shape (number of date-2 points in the tile,), in the same order as
        ``test.tile["segment"]``. A point that is in no cylinder (no date-1 points around it) gets label 0.
        If ``return_scores=True``, returns ``(prediction, mean_log_probs, counts)``.

    Raises:
        ValueError: If the model returns a tensor of the wrong shape.
    """
    dev = torch.device(device)
    model.to(dev).eval()
    n_tile = len(test.tile["coord"])
    votes = torch.zeros(n_tile, n_classes)
    counts = torch.zeros(n_tile, dtype=torch.int32)
    loader = DataLoader(
        test,
        batch_size=batch_size,
        collate_fn=collate,
        num_workers=num_workers,
        pin_memory=(dev.type == "cuda"),
    )
    for batch in loader:
        scores = model({key: value.to(dev, non_blocking=True) for key, value in batch.items()})
        if scores.shape != (len(batch["coord"]), n_classes):
            raise ValueError(f"the model returned shape {tuple(scores.shape)}, "
                             f"expected {(len(batch['coord']), n_classes)}: one row per date-2 point")
        idx = batch["index"]
        votes.index_add_(0, idx, scores.log_softmax(dim=1).cpu())
        counts.index_add_(0, idx, torch.ones(len(idx), dtype=torch.int32))
    pred = votes.argmax(dim=1)
    if return_scores:
        mean_scores = votes / counts.clamp(min=1).unsqueeze(1).to(votes.dtype)
        return pred, mean_scores, counts
    return pred
