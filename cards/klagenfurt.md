---
license: cc-by-nc-sa-4.0
pretty_name: MultiChange3D Klagenfurt LiDAR, 1 m tiles
tags: [point-cloud, lidar, change-detection]
viewer: false
---
# MultiChange3D Klagenfurt LiDAR, 1 m tiles

Pairs of real airborne LiDAR point clouds of Klagenfurt (Austria) at two dates, with a change label for every point.
This is the "Airborne LiDAR, City" scene of MultiChange3D, made comparable to the simulated LiDAR of Urb3DCD-V2:
same 1 m grid, same point density, same tile size.

Load it with the `data-lidar` Python package, or with `numpy.load`.

## Format

`<Val|Test>/<column>_<row>.npz`: 2 Val tiles (west) and 6 Test tiles (centre and east). One file is one pair of clouds.

- `coord` (N, 3), `coord_t1` (M, 3) float32: date 2 and date 1, metres relative to `origin`
- `segment` (N,), `segment_t1` (M,) int8: 0 unchanged, 1 changed (removed on date 1, added on date 2)
- `origin` (3,) float64, `label_names`, `grid_size` (1.0 m)

## Changes made to the original data

- Kept one point per 1 m voxel: the mean position and the most common label.
- Removed random points of each date until its density equals the mean density of the Urb3DCD-V2 test scenes.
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
