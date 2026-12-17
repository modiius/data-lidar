import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

import data_lidar as dl


@pytest.fixture
def folder(tmp_path):
    """Two tiles of 200 x 150 m. Label 1 is rare, and date 1 is empty where x > 120."""
    rng = np.random.default_rng(0)
    for name in ("a", "b"):
        coord = rng.uniform(0, [200, 150, 10], (5000, 3)).astype("f4")
        coord_t1 = rng.uniform(0, [120, 150, 10], (4000, 3)).astype("f4")
        np.savez(tmp_path / f"{name}.npz", coord=coord, coord_t1=coord_t1,
                 segment=(coord[:, 0] > 180).astype("i1"), segment_t1=np.full(4000, -1, "i1"),
                 label_names=["unchanged", "changed"])
    return tmp_path


def test_test_cylinders_are_complete_and_aligned(folder):
    test = dl.TestCylinders(folder / "a.npz", radius=50, step=25)
    tile = np.load(folder / "a.npz")
    votes = np.zeros(5000)
    for centre, sample in zip(test.centres, test):
        index = sample["index"].numpy()
        votes[index] += 1
        inside = np.linalg.norm(tile["coord"][:, :2] - centre, axis=1) <= 50
        inside_t1 = np.linalg.norm(tile["coord_t1"][:, :2] - centre, axis=1) <= 50
        assert np.array_equal(np.sort(index), np.flatnonzero(inside))
        assert len(sample["coord_t1"]) == inside_t1.sum()
        assert np.array_equal(sample["segment"], tile["segment"][index])
        # both dates are shifted by the same vector, and their joint minimum is 0
        shift = tile["coord"][index] - sample["coord"].numpy()
        assert np.allclose(shift, np.minimum(tile["coord"][inside].min(0), tile["coord_t1"][inside_t1].min(0)), atol=1e-4)
        assert torch.equal(torch.cat([sample["coord"], sample["coord_t1"]]).min(0).values, torch.zeros(3))
    near_date1 = tile["coord"][:, 0] < 120
    assert (votes[near_date1] > 0).all()


def test_step_too_large(folder):
    with pytest.raises(ValueError):
        dl.TestCylinders(folder / "a.npz", radius=50, step=71)


def test_collate(folder):
    test = dl.TestCylinders(folder / "a.npz")
    batch = next(iter(DataLoader(test, batch_size=4, collate_fn=dl.collate)))
    n, n_t1 = batch["offset"][-1], batch["offset_t1"][-1]
    assert {key: (tuple(value.shape), value.dtype) for key, value in batch.items()} == {
        "coord": ((n, 3), torch.float32), "coord_t1": ((n_t1, 3), torch.float32),
        "feat": ((n, 1), torch.float32), "feat_t1": ((n_t1, 1), torch.float32),
        "segment": ((n,), torch.int64), "index": ((n,), torch.int64),
        "offset": ((4,), torch.int64), "offset_t1": ((4,), torch.int64)}
    start, end = batch["offset"][1], batch["offset"][2]
    assert torch.equal(batch["coord"][start:end], test[2]["coord"])


def test_train_cylinders_random_numbers(folder):
    def two_epochs(seed, workers):
        torch.manual_seed(seed)
        train = dl.TrainCylinders(folder, samples=12)
        loader = DataLoader(train, batch_size=1, collate_fn=dl.collate, num_workers=workers)
        return [[batch["index"].tolist() for batch in loader] for _ in range(2)]

    for workers in (0, 2):
        first, second = two_epochs(seed=0, workers=workers)
        # new samples in every worker and epoch (two equal draws can happen by chance)
        assert len({str(sample) for sample in first + second}) >= 22
        assert two_epochs(seed=0, workers=workers) == [first, second]
        assert two_epochs(seed=1, workers=workers) != [first, second]


def test_train_cylinders_classes_and_empty_date1(folder):
    train = dl.TrainCylinders(folder, samples=600, radius=20)
    count = np.bincount(train.candidates[:, 2].astype(int))
    assert np.allclose(train.class_weights, np.sqrt(count.mean() / count))
    samples = list(train)
    assert any(len(sample["coord_t1"]) == 0 for sample in samples)
    assert dl.collate(samples)["offset_t1"][-1] == sum(len(sample["coord_t1"]) for sample in samples)


def test_download(monkeypatch, tmp_path):
    huggingface_hub = pytest.importorskip("huggingface_hub")
    calls = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda repo, repo_type: calls.append((repo, repo_type)) or str(tmp_path))
    assert dl.download("klagenfurt") == tmp_path
    assert calls == [(f"{dl.dataset.HF_USER}/klagenfurt-1m-tiles", "dataset")]


class SmallModel(torch.nn.Module):
    """Scores depend on the position in the cylinder, so overlapping cylinders disagree. Dropout only acts in training."""

    def __init__(self, n_classes=3):
        super().__init__()
        self.layers = torch.nn.Sequential(torch.nn.Linear(3, 16), torch.nn.Tanh(), torch.nn.Dropout(0.5),
                                          torch.nn.Linear(16, n_classes))

    def forward(self, batch):
        return self.layers(batch["coord"] / 10)


def test_predict_adds_up_overlapping_cylinders(folder):
    torch.manual_seed(0)
    model, test = SmallModel(), dl.TestCylinders(folder / "a.npz")
    prediction = dl.predict(model, test, n_classes=3)

    votes, single = np.zeros((5000, 3)), set()
    for sample in test:  # the same by hand, one cylinder and one point at a time
        probability = torch.softmax(model(sample), dim=1).detach().double().numpy()
        for point, row in zip(sample["index"].tolist(), probability):
            votes[point] += np.log(row)
            single.add((point, int(row.argmax())))
    assert np.array_equal(prediction, votes.argmax(axis=1))
    assert len(single) > (votes[:, 0] != 0).sum()  # some points did get different labels in different cylinders
    assert (prediction[votes[:, 0] == 0] == 0).all() and (votes[:, 0] == 0).any()  # points in no cylinder
    assert prediction.dtype == torch.int64 and not prediction.requires_grad
    assert torch.equal(prediction, dl.predict(model.train(), test, n_classes=3, batch_size=7))


def test_predict_wrong_shape(folder):
    test = dl.TestCylinders(folder / "a.npz")
    with pytest.raises(ValueError, match="one row per date-2 point"):
        dl.predict(SmallModel(n_classes=2), test, n_classes=3)


def test_train_cylinders_augment_jitter_min_points_and_loss_weights(tmp_path):
    rng = np.random.default_rng(0)
    for name in ("a", "b"):
        coord = rng.uniform(0, [200, 150, 10], (5000, 3)).astype("f4")
        # Date 1 overlaps almost all of Date 2, with a small edge strip missing to exercise min_points retries
        coord_t1 = rng.uniform(0, [180, 150, 10], (4500, 3)).astype("f4")
        np.savez(
            tmp_path / f"{name}.npz",
            coord=coord,
            coord_t1=coord_t1,
            segment=(coord[:, 0] > 165).astype("i1"),
            segment_t1=np.full(4500, -1, "i1"),
            label_names=["unchanged", "changed"],
        )

    torch.manual_seed(0)
    train = dl.TrainCylinders(
        tmp_path,
        samples=40,
        radius=50,
        center_jitter=5.0,
        min_points=16,
        augment=True,
        random_z_rotation=True,
        random_flip=True,
        scale_range=(0.95, 1.05),
        jitter_std=0.01,
        jitter_clip=0.05,
        point_dropout=0.05,
    )
    w = train.loss_weights(num_classes=2)
    assert w.shape == (2,) and w.dtype == torch.float32
    assert np.isclose(w.mean().item(), 1.0, atol=1e-5)
    assert w[1] > w[0]  # rare class 1 gets higher weight

    samples = [train[i] for i in range(len(train))]
    for s in samples:
        assert len(s["coord"]) >= 16 and len(s["coord_t1"]) >= 16
        assert s["coord"].dtype == torch.float32 and s["coord_t1"].dtype == torch.float32
        assert len(s["feat"]) == len(s["coord"]) and len(s["segment"]) == len(s["coord"])
        assert len(s["feat_t1"]) == len(s["coord_t1"])
        # After joint-min shift + jitter + optional dropout, min cannot go below -jitter_clip
        joint_min = torch.cat([s["coord"], s["coord_t1"]], dim=0).min(dim=0).values
        assert (joint_min >= -0.051).all()

    # Without jitter/dropout, geometric augs re-normalise joint min back to exact 0
    geom_only = dl.augment_cylinder(samples[0], jitter_std=0.0, point_dropout=0.0)
    assert torch.allclose(torch.cat([geom_only["coord"], geom_only["coord_t1"]], dim=0).min(dim=0).values, torch.zeros(3), atol=1e-5)

    # Deterministic across workers with same torch seed
    def run_once(seed):
        torch.manual_seed(seed)
        loader = DataLoader(train, batch_size=2, collate_fn=dl.collate, num_workers=2)
        return [b["coord"].clone() for b in loader]

    r1, r2 = run_once(7), run_once(7)
    assert all(torch.equal(a, b) for a, b in zip(r1, r2))


def test_augment_cylinder_handles_empty_date1(folder):
    tile = dl.dataset.load_tile(folder / "a.npz")
    sample = dl.dataset.cut_cylinder(tile, (190.0, 75.0), radius=20.0)
    assert len(sample["coord_t1"]) == 0 and len(sample["coord"]) > 0
    aug = dl.augment_cylinder(sample)
    assert len(aug["coord_t1"]) == 0 and len(aug["coord"]) > 0
    assert aug["coord"].dtype == torch.float32


def test_predict_return_scores_and_iris_centre_mode(folder):
    torch.manual_seed(0)
    model = SmallModel(n_classes=3)
    for mode in ("lattice", "iris"):
        test = dl.TestCylinders(folder / "a.npz", radius=50, step=25, centre_mode=mode)
        pred_only = dl.predict(model, test, n_classes=3, batch_size=4)
        pred, mean_scores, counts = dl.predict(model, test, n_classes=3, batch_size=4, return_scores=True)
        assert torch.equal(pred, pred_only)
        assert mean_scores.shape == (5000, 3) and counts.shape == (5000,)
        has = counts > 0
        assert has.any()
        assert torch.equal(mean_scores[has].argmax(dim=1), pred[has])
        assert (mean_scores[has] <= 1e-5).all()  # log-probabilities are <= 0
