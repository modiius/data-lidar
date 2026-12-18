import zipfile

import numpy as np
import pytest

from data_lidar import prepare


def add_ply(zip_file, path, xyz, labels, field="label_ch", order=">"):
    """Write a small binary PLY file into a zip."""
    points = np.zeros(len(xyz), [("x", order + "f4"), ("y", order + "f4"), ("z", order + "f4"),
                                 ("red", "u1"), (field, "i1" if field == "label_ch" else order + "f4")])
    points["x"], points["y"], points["z"] = xyz.T
    points[field] = labels
    label_type = "char" if field == "label_ch" else "float"
    endian = "big" if order == ">" else "little"
    header = (f"ply\nformat binary_{endian}_endian 1.0\nelement vertex {len(xyz)}\ncomment test\n"
              "property float x\nproperty float y\nproperty float z\nproperty uchar red\n"
              f"property {label_type} {field}\nend_header\n")
    zip_file.writestr(path, header.encode() + points.tobytes())


def test_read_ply_both_byte_orders_in_chunks(tmp_path):
    xyz = np.random.default_rng(0).random((10, 3)).astype("f4")
    labels = np.arange(10) % 2
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as zip_file:
        add_ply(zip_file, "big.ply", xyz, labels, "label_ch", ">")
        add_ply(zip_file, "little.ply", xyz, labels, "cd_type", "<")
    with zipfile.ZipFile(tmp_path / "a.zip") as zip_file:
        for path, field in [("big.ply", "label_ch"), ("little.ply", "cd_type")]:
            chunks = list(prepare.read_ply(zip_file, path, field, chunk=4))
            assert [len(c[0]) for c in chunks] == [4, 4, 2]
            assert np.array_equal(np.concatenate([c[0] for c in chunks]), xyz)
            assert np.array_equal(np.concatenate([c[1] for c in chunks]), labels)


def test_grid_subsample_matches_a_plain_loop():
    rng = np.random.default_rng(0)
    xyz = rng.uniform(-3, 3, (2000, 3)) + [1_800_000, -20, 5]  # large and negative coordinates
    labels = rng.integers(0, 3, 2000)
    voxels = {}
    for point, label in zip(xyz, labels):
        voxels.setdefault(tuple(np.round(point)), []).append((point, label))
    expected = [voxels[v] for v in sorted(voxels)]
    expected_xyz = [np.mean([p for p, _ in v], axis=0) for v in expected]
    expected_labels = [np.bincount([label for _, label in v]).argmax() for v in expected]

    chunks = [(xyz[i:i + 300], labels[i:i + 300]) for i in range(0, 2000, 300)]
    for parts in (chunks, [(xyz, labels)]):  # the chunk size must not matter
        new_xyz, new_labels = prepare.grid_subsample(parts, 1.0, 3)
        assert np.allclose(new_xyz, expected_xyz, rtol=0, atol=1e-6)
        assert np.array_equal(new_labels, expected_labels)


def test_density_ignores_empty_ground():
    xyz = np.array([[0, 0, 0], [1, 1, 0], [100, 100, 0]])  # 3 points in 2 cells of 25 m2
    assert prepare.density(xyz) == 3 / 50


def test_build_both_datasets(tmp_path):
    rng = np.random.default_rng(0)
    # sparse flat Lyon scene, and a Klagenfurt scene with 1 point per m2 in "centre north" only
    lyon = np.column_stack([rng.uniform(0, 300, (20_000, 2)) + 1_800_000, np.full(20_000, 170)])
    x, y = np.meshgrid(np.arange(1380, 1780), np.arange(1200, 1600))
    klagenfurt = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, 440)])
    with zipfile.ZipFile(tmp_path / "u.zip", "w") as zip_file:
        for number in (0, 1):
            for folder in ("1-Lidar05/Test", "5-MultiSensor/Test"):
                add_ply(zip_file, f"data/{folder}/LyonS/pointCloud{number}.ply", lyon, number)
    with zipfile.ZipFile(tmp_path / "k.zip", "w") as zip_file:
        for number in (0, 1):
            add_ply(zip_file, f"Klagenfurt/pair01/pointCloud{number}.ply", klagenfurt, number, "cd_type", "<")
    prepare.build_urb3dcd(tmp_path / "u.zip", tmp_path / "urb")
    prepare.build_klagenfurt(tmp_path / "k.zip", tmp_path / "klag", tmp_path / "urb")

    assert {str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*.npz")} == {
        "urb/Test/LyonS.npz", "klag/Test/centre_north.npz"}
    urb = np.load(tmp_path / "urb/Test/LyonS.npz")
    tile = np.load(tmp_path / "klag/Test/centre_north.npz")
    assert set(urb["segment_t1"]) == {-1} and set(urb["segment"]) == {1}
    assert set(tile["segment_t1"]) == {0} and set(tile["segment"]) == {1}
    assert tile["coord"].dtype == np.float32 and tile["segment"].dtype == np.int8
    assert np.array_equal(tile["origin"], [1380, 1200, 440])
    assert np.isclose(prepare.density(tile["coord"]), prepare.density(urb["coord"]), rtol=0.02)


def test_thin_voxel_reaches_the_target_density():
    rng = np.random.default_rng(0)
    xyz = np.column_stack([rng.uniform(0, 200, (40_000, 2)), rng.uniform(0, 1, 40_000)])  # 1 point per m2
    labels = (xyz[:, 0] > 100).astype(int)
    thin_xyz, thin_labels, size = prepare.thin_voxel(xyz, labels, 0.25, 2)
    assert abs(prepare.density(thin_xyz) / 0.25 - 1) < 0.005
    assert 1.5 < size < 2.5  # about one point per 2 x 2 m
    assert set(thin_labels) == {0, 1}
    # evenly spaced: almost no point has a neighbour much closer than the voxel size
    from scipy.spatial import cKDTree
    distance = cKDTree(thin_xyz[:, :2]).query(thin_xyz[:, :2], k=2)[0][:, 1]
    assert np.mean(distance < size / 4) < 0.02


def test_build_klagenfurt_voxel(tmp_path):
    rng = np.random.default_rng(0)
    lyon = np.column_stack([rng.uniform(0, 300, (20_000, 2)) + 1_800_000, np.full(20_000, 170)])
    x, y = np.meshgrid(np.arange(1380, 1780), np.arange(1200, 1600))
    klagenfurt = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, 440)])
    with zipfile.ZipFile(tmp_path / "u.zip", "w") as zip_file:
        for number in (0, 1):
            add_ply(zip_file, f"data/1-Lidar05/Test/LyonS/pointCloud{number}.ply", lyon, number)
    with zipfile.ZipFile(tmp_path / "k.zip", "w") as zip_file:
        for number in (0, 1):
            add_ply(zip_file, f"Klagenfurt/pair01/pointCloud{number}.ply", klagenfurt, number, "cd_type", "<")
    prepare.build_urb3dcd(tmp_path / "u.zip", tmp_path / "urb")
    grid = prepare.read_klagenfurt(tmp_path / "k.zip")
    prepare.build_klagenfurt(None, tmp_path / "klag", tmp_path / "urb", "voxel", grid)

    tile = np.load(tmp_path / "klag/Test/centre_north.npz")
    target = prepare.density(np.load(tmp_path / "urb/Test/LyonS.npz")["coord"])
    assert str(tile["thinning"]) == "voxel" and tile["voxel_size"].shape == (2,)
    assert abs(prepare.density(tile["coord"]) / target - 1) < 0.05
    with pytest.raises(ValueError):
        prepare.build_klagenfurt(None, tmp_path / "x", tmp_path / "urb", "nearest", grid)
