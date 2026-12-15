---
license: cc-by-4.0
pretty_name: Urb3DCD-V2 LiDAR, 1 m tiles
tags: [point-cloud, lidar, change-detection]
viewer: false
---
# Urb3DCD-V2 LiDAR, 1 m tiles

Pairs of simulated airborne LiDAR point clouds of Lyon at two dates, with a change label for every point of date 2.
This is the low-density LiDAR part (`1-Lidar05`) of Urb3DCD-V2, subsampled to a 1 m grid.

Load it with the `data-lidar` Python package, or with `numpy.load`.

## Format

`<Train|Val|Test>/<scene>.npz`: 10 Train, 2 Val and 3 Test scenes (the original splits). One file is one pair of clouds.

- `coord` (N, 3), `coord_t1` (M, 3) float32: date 2 and date 1, metres relative to `origin`
- `segment` (N,) int8: labels of date 2: 0 unchanged, 1 new building, 2 demolition, 3 new vegetation, 4 vegetation growth,
  5 missing vegetation, 6 mobile objects
- `segment_t1` (M,) int8: all -1 (date 1 is not annotated)
- `origin` (3,) float64, `label_names`, `grid_size` (1.0 m)

## Changes made to the original data

- Kept one point per 1 m voxel: the mean position and the most common label.
- Kept only the coordinates and the change labels, with coordinates relative to `origin`, and converted PLY to npz.

## Source, licence and citation

Original: [Urb3DCD on IEEE DataPort](https://ieee-dataport.org/open-access/urb3dcd-urban-point-clouds-simulated-dataset-3d-change-detection)
by Iris de Gélis, Sébastien Lefèvre and Thomas Corpetti, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
These tiles have the same licence. Please cite the original authors:

> I. de Gélis, S. Lefèvre, T. Corpetti. Change Detection in Urban Point Clouds: An Experimental Comparison with Simulated
> 3D Datasets. Remote Sensing, 13(13), 2629, 2021. https://doi.org/10.3390/rs13132629
>
> I. de Gélis, S. Lefèvre, T. Corpetti. Siamese KPConv: 3D multiple change detection from raw point clouds using deep
> learning. ISPRS Journal of Photogrammetry and Remote Sensing, 197, 274-291, 2023. https://doi.org/10.1016/j.isprsjprs.2023.02.001
