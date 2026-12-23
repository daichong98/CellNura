# Local data

Set the following paths in [the configuration](../configs/release.json). Use the exact `image_id` values in [the training split](../artifacts/training_split_manifest.csv). Resolve relative paths inside a CSV from that CSV's directory.

| Default file | Columns | Contents |
| --- | --- | --- |
| `image_index.csv` | `image_id,path` | One RGB image per row. For a stacked `.npy` array add a zero-based `array_index` column. |
| `segmentation_index.csv` | `image_id,path` | One JSON file per image with a `nuc` dictionary keyed by integer instance IDs. Each nucleus needs `centroid` as `[x, y]` and may include `contour` points. |
| `training_ground_truth.csv` | `image_id,instance_id,cx,cy,class_id` | Training and validation centroids in pixel coordinates. Use the [dataset class IDs](../docs/EVALUATION_PROTOCOL.md). |

Keep raw images, annotations and identifiers local. Only this README is tracked under `data/`.
