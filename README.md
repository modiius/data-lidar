# data-lidar

Pairs of airborne LiDAR point clouds (date 1 and date 2) for change detection, ready for PyTorch.
One dataset is simulated, the other is real (in two versions), and all have the same format:

| Name | Data | Tiles | Labels of date 2 |
|---|---|---|---|
| `urb3dcd_v2` | Urb3DCD-V2, simulated LiDAR of Lyon | 10 Train, 2 Val, 3 Test | 7 classes |
| `klagenfurt` | MultiChange3D, real LiDAR of Klagenfurt, thinned at random | 2 Val, 6 Test | unchanged, changed |
| `klagenfurt_voxel` | the same, thinned with a larger voxel grid | 2 Val, 6 Test | unchanged, changed |

So a model can be trained on simulated data and tested on real data.

Both Klagenfurt versions have the point density of Urb3DCD. `klagenfurt` keeps random points, so the spacing between
points is uneven: some close pairs, some gaps. `klagenfurt_voxel` keeps one point per voxel of about 2 m, so the points
are evenly spaced, like the simulated scans. Small changes may shrink or vanish in the larger voxels.

## Install

```bash
pip install "git+https://github.com/modiius/data-lidar.git"
```

## Use

```python
from torch.utils.data import DataLoader
from data_lidar import download, TestCylinders, TrainCylinders, collate, predict

root = download("urb3dcd_v2")                                  # or any local folder of tiles
train = TrainCylinders(root / "Train", samples=6000)           # random cylinders, 6000 per epoch
test = TestCylinders(root / "Test" / "LyonS.npz", step=25)     # overlapping cylinders that cover one tile

for batch in DataLoader(train, batch_size=4, collate_fn=collate):
    print(batch["coord"].shape, batch["coord_t1"].shape, batch["segment"].shape)
```

- A sample is a cylinder: all points of both dates within 50 m (`radius`) of one centre.
- `TrainCylinders` draws rare classes more often. Every epoch gives new cylinders; call `torch.manual_seed`
  first to repeat a run. There is **no data augmentation**; the original code rotates and jitters the cylinders, so add that
  in your training code if you want it.
- With `num_workers` above 0, put the code of a script under `if __name__ == "__main__":`.
- The notebooks in `examples/` install the package and run as they are, also in the browser:
  - `01_download.ipynb` downloads both datasets and lists the tiles. [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/modiius/data-lidar/blob/main/examples/01_download.ipynb)
  - `02_visualise.ipynb` shows one sample of each dataset. [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/modiius/data-lidar/blob/main/examples/02_visualise.ipynb)
  - `03_c2c_baseline.ipynb` scores a simple baseline on both datasets and shows how to score your own model. [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/modiius/data-lidar/blob/main/examples/03_c2c_baseline.ipynb)
  - `04_predict.ipynb` shows with a dummy model how to test your own model with `predict`. [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/modiius/data-lidar/blob/main/examples/04_predict.ipynb)

Test cylinders overlap, so a point gets several predictions. `predict` adds them up (log-probabilities, as in the
original code) and returns one label per date-2 point of the tile:

```python
prediction = predict(model, test, n_classes=7, device="cuda")  # compare with test.tile["segment"]
```

The model gets a batch (see below) and must return one row of scores per date-2 point: shape (N, n_classes).
`n_classes` belongs to the training data: 7 for a model trained on Urb3DCD, also when you test it on Klagenfurt.

The two datasets have different labels. What they share is "this date-2 point was not there at date 1".
`ADDED` lists the labels that mean this: `{"urb3dcd_v2": [1, 3, 4, 6], "klagenfurt": [1], "klagenfurt_voxel": [1]}`.

## Batch format

A dict of tensors, following the [Pointcept](https://github.com/Pointcept/Pointcept) convention.
The samples of a batch are joined into one long list of points; N and M are the total numbers of points.

| Key | Shape and type | Meaning |
|---|---|---|
| `coord`, `coord_t1` | (N, 3), (M, 3) float32 | xyz in metres of date 2 and date 1, shifted together so that each sample starts at 0 |
| `feat`, `feat_t1` | (N, 1), (M, 1) float32 | all ones, the only input feature of the original model |
| `offset`, `offset_t1` | (B,) int64 | where each sample ends: sample i is `coord[offset[i-1]:offset[i]]` |
| `segment` | (N,) int64 | label of each date-2 point |
| `index` | (N,) int64 | position of each date-2 point in its tile |

In training, date 1 of a sample can be empty.

## Tile format

`<Train|Val|Test>/<tile>.npz`, read with `numpy.load`. One tile is one pair of clouds.

| Key | Shape and type | Meaning |
|---|---|---|
| `coord`, `coord_t1` | (N, 3), (M, 3) float32 | xyz of date 2 and date 1, in metres relative to `origin` |
| `segment`, `segment_t1` | (N,), (M,) int8 | labels; -1 = not annotated (always the case for date 1 of Urb3DCD) |
| `origin` | (3,) float64 | add this to get map coordinates |
| `label_names` | strings | name of label 0, 1, ... |
| `grid_size` | float64 | 1.0 (metres) |

Urb3DCD labels: 0 unchanged, 1 new building, 2 demolition, 3 new vegetation, 4 vegetation growth,
5 missing vegetation, 6 mobile objects. Klagenfurt labels: 0 unchanged, 1 changed (removed on date 1, added on date 2).

## Rebuild the tiles

Download `Urb3DCD_V2.zip` from [IEEE DataPort](https://ieee-dataport.org/open-access/urb3dcd-urban-point-clouds-simulated-dataset-3d-change-detection)
and the "Airborne LiDAR, City" scene from [MultiChange3D](https://github.com/3DOM-FBK/multichange3d) as `Klagenfurt.zip`
(with `Klagenfurt/pair01/pointCloud0.ply` and `pointCloud1.ply` inside). Then:

```bash
python -m data_lidar.prepare Urb3DCD_V2.zip Klagenfurt.zip OUT
```

This takes about 16 minutes and 2.5 GB of memory. What it does:

1. Keep one point per 1 m voxel: the mean position and the most common label.
2. Klagenfurt is much denser than Urb3DCD. Bring each date to the density of the Urb3DCD test tiles, in two ways:
   `klagenfurt` removes random points; `klagenfurt_voxel` keeps one point per voxel again, with the voxel size
   (found by bisection, about 2 m) that gives that density. Its tiles store the size of each date as `voxel_size`.
3. Cut Klagenfurt into tiles of 1036 x 758 m, the size of an Urb3DCD test tile. The west is `Val`, the rest is `Test`.

## Upload the tiles

```bash
hf auth login
hf upload USER/urb3dcd-v2-1m-tiles OUT/urb3dcd_v2 . --repo-type dataset
hf upload USER/urb3dcd-v2-1m-tiles cards/urb3dcd_v2.md README.md --repo-type dataset
hf upload USER/klagenfurt-1m-tiles OUT/klagenfurt . --repo-type dataset
hf upload USER/klagenfurt-1m-tiles cards/klagenfurt.md README.md --repo-type dataset
hf upload USER/klagenfurt-voxel-tiles OUT/klagenfurt_voxel . --repo-type dataset
hf upload USER/klagenfurt-voxel-tiles cards/klagenfurt_voxel.md README.md --repo-type dataset
```

Then set `HF_USER` in `src/data_lidar/dataset.py` to the same user name.

## What comes from where

"Original" is [torch-points3d-SiameseKPConv](https://github.com/IdeGelis/torch-points3d-SiameseKPConv) by Iris de Gélis,
built on Torch-Points3D. Links to the exact lines are above each function.

| Part | Origin |
|---|---|
| `read_ply` | adapted from the original `read_from_ply` |
| `grid_subsample` | adapted from the original `GridSampling3D` and `group_data`; the reading in chunks (`merge_voxels`) is new |
| `load_tile`, `cut_cylinder` | adapted from the original `_load_save`, `_get_tree`, `CylinderSampling` and `Pair.normalise` |
| `TestCylinders` | adapted from the original `_prepare_centers` and `get`; the regular 2D lattice of centres is new |
| `TrainCylinders` | adapted from the original `_prepare_centers` and `_get_random`; random numbers from torch |
| `predict` | adapted from the voting in the original `Urb3DCDTracker` |
| `density`, both thinnings (`thin_voxel` reuses `grid_subsample`), Klagenfurt tiles, tile format, `collate`, `download` | new |

## Licences

- New code: MIT. Adapted code: BSD, Copyright (c) 2020, Principia Labs Ltd. Both texts are in `LICENSE`.
- Urb3DCD-V2 and our tiles of it: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- MultiChange3D and both versions of our Klagenfurt tiles: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), so no commercial use.

## Please cite

- I. de Gélis, S. Lefèvre, T. Corpetti. *Change Detection in Urban Point Clouds: An Experimental Comparison with
  Simulated 3D Datasets.* Remote Sensing, 13(13), 2629, 2021. https://doi.org/10.3390/rs13132629
- I. de Gélis, S. Lefèvre, T. Corpetti. *Siamese KPConv: 3D multiple change detection from raw point clouds using deep
  learning.* ISPRS Journal of Photogrammetry and Remote Sensing, 197, 274-291, 2023. https://doi.org/10.1016/j.isprsjprs.2023.02.001
- Z. Wang, P. Trybała, A. Wieser, F. Remondino. *MultiChange3D: A Multi-Scene, Multi-Sensor Dataset for Benchmarking 3D
  Geometric Change Detection.* ISPRS Annals, XI-2-2026, 639-646, 2026. https://doi.org/10.5194/isprs-annals-XI-2-2026-639-2026
