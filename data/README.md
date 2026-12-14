# Input formats

Use UTF-8 CSV files with a header row. Only this guide is tracked under
`data/`. Choose either a labeled grid table or the point preparation route.

## Labeled grid table

Supply one row per grid cell. The default input is
`data/processed/grid_features_labeled_500m.csv`. Use `--data` for other paths.

| Column | Meaning |
| --- | --- |
| `grid_id` | Unique nonempty identifier |
| `lon_idx`, `lat_idx` | Integer column and row in a regular grid. Each pair must be unique. |
| `is_cluster` | 1 for a known cluster cell, 0 otherwise |
| `POI总量` | Total environmental POIs, including categories outside the 11 below |
| `center_lon`, `center_lat` | Optional coordinates for mapping |

Include all 11 category count columns below. Use zero for absent categories.
Counts must be nonnegative integers and their sum cannot exceed `POI总量`.

| Grid column | English description | Raw category in `行业大` |
| --- | --- | --- |
| 交通设施 | Transportation | 交通设施服务 |
| 休闲娱乐 | Recreation | 体育休闲服务 |
| 住宿服务 | Accommodation | 住宿服务 |
| 公共服务_政府 | Government and public services | 政府机构及社会团体 |
| 医疗服务 | Health care | 医疗保健服务 |
| 商业_购物 | Retail | 购物服务 |
| 商业_餐饮 | Food services | 餐饮服务 |
| 商务办公 | Business and office | 商务住宅 |
| 科教文化 | Science, education and culture | 科教文化服务 |
| 金融服务 | Finance | 金融保险服务 |
| 风景名胜 | Scenic attractions | 风景名胜 |

The trainer excludes cells with zero total POIs and checks for at least
seven nonempty cells per class to support the split and inner folds. It
recomputes retail plus food counts (`商业密度`), Shannon entropy normalized
by log(11) (`功能混合度`) and the fraction of the 11 categories present
(`服务多样性`). Entropy is zero if all 11 counts are zero.

## Point files

`python prepare_data.py` reads every `*.csv` directly inside each folder.

- `data/raw/environment_poi/` holds environmental points with longitude
  (`经度`), latitude (`纬度`) and category (`行业大`). Keep separate creative
  enterprise inventories out of this folder.
- `data/raw/cluster_poi/` holds points marking known clusters with
  `经度` and `纬度`. An optional first line may precede the header.

Use the same coordinate system for both layers. The default grid uses the
Suzhou study extent and degree increments approximating 500 m. Adjust the
bounds, increments and category mapping in `prepare_data.py` for another
area, or supply a prepared grid. Invalid coordinates and points outside the
grid are discarded. Only cells with environmental points are retained.
A cell receives label 1 if it contains at least one known cluster point.
The script writes the default grid table. To choose alternate paths, run

```bash
python prepare_data.py --raw-dir path/to/raw --output path/to/grid.csv
```
