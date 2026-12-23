# Image-level splits

CellNura uses `training_split_manifest.csv` to assign images to training, validation and test sets. PanNuke has three outer folds. CoNSeP and CRCHisto each have one fixed split.

Baseline adapters use `split_manifest.csv` together with `baselines/external_validation_splits.json`. The five CSVs in `images/` list all test images for each partition, including those with no detected nuclei.
