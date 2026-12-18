---
license: cc-by-nc-sa-4.0
pretty_name: MultiChange3D Klagenfurt LiDAR, voxel-thinned tiles
tags: [point-cloud, lidar, change-detection]
viewer: false
---
# MultiChange3D Klagenfurt LiDAR, voxel-thinned tiles

Pairs of real airborne LiDAR point clouds of Klagenfurt (Austria) at two dates, with a change label for every point.
This is the "Airborne LiDAR, City" scene of MultiChange3D, made comparable to the simulated LiDAR of Urb3DCD-V2:
same point density, same tile size.

This is the second version of [klagenfurt-1m-tiles](https://huggingface.co/datasets/modyybiick/klagenfurt-1m-tiles).
Both have the density of Urb3DCD-V2, but they reach it differently. That version keeps random points, so the spacing
between points is uneven. This version keeps one point per voxel of about 2 m, so the points are evenly spaced, like the
simulated scans. Small changes may shrink or vanish in the larger voxels.

Load it with the `data-lidar` Python package, or with `numpy.load`.

## Format

`<Val|Test>/<column>_<row>.npz`: 2 Val tiles (west) and 6 Test tiles (centre and east). One file is one pair of clouds.

- `coord` (N, 3), `coord_t1` (M, 3) float32: date 2 and date 1, metres relative to `origin`
- `segment` (N,), `segment_t1` (M,) int8: 0 unchanged, 1 changed (removed on date 1, added on date 2)
- `origin` (3,) float64, `label_names`, `grid_size` (1.0 m, the first grid)
- `thinning` ("voxel"), `voxel_size` (2,) float64: the voxel size of the second grid, for date 1 and date 2

## Changes made to the original data

- Kept one point per 1 m voxel: the mean position and the most common label.
- Grid-subsampled each date again, with the voxel size that makes its density equal to the mean density of the
  Urb3DCD-V2 test scenes (found by bisection; again the mean position and the most common label).
- Cut the scene into tiles of 1036 x 758 m and left out tiles with fewer than 10,000 points at either date.
- Kept only the coordinates and the change labels, with coordinates relative to `origin`, and converted PLY to npz.

## Source, licence and citation

Original: [MultiChange3D](https://github.com/3DOM-FBK/multichange3d) by Zhaoyi Wang, Paweł Trybała, Andreas Wieser and
Fabio Remondino, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
These tiles have the same licence: credit the authors, no commercial use, share changed versions under the same licence.
The MultiChange3D authors did not make or check this version. Please cite:

> Z. Wang, P. Trybała, A. Wieser, F. Remondino. MultiChange3D: A Multi-Scene, Multi-Sensor Dataset for Benchmarking 3D
> Geometric Change Detection. ISPRS Annals of the Photogrammetry, Remote Sensing and Spatial Information Sciences,
> XI-2-2026, 639-646, 2026. https://doi.org/10.5194/isprs-annals-XI-2-2026-639-2026
