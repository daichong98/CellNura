# Comparison methods

Use this directory to run the comparison methods independently of CellNura training. Run all commands below from the repository root.

## Installation

Choose a Python environment for the method you plan to run. The files pin different versions of NumPy, SciPy and other packages. Install each dependency set in a separate environment.

| Methods | Dependencies |
| --- | --- |
| Mask R-CNN, DIST, Micro-Net, HoVer-Net, traditional classifiers and the shared PyTorch classifier | [torch.txt](requirements/torch.txt) |
| CellViT and CellViT++ | [cellvit.txt](requirements/cellvit.txt) |
| TSFD | [tensorflow.txt](requirements/tensorflow.txt) |
| StarDist detector | [stardist.txt](requirements/stardist.txt), which includes `tensorflow.txt` |

For example, to prepare the PyTorch environment and preview a HoVer-Net training run, use

```bash
python -m pip install -r baselines/requirements/torch.txt
python -m baselines list
python -m baselines run hovernet train --dataset pannuke --fold 1 --dry-run
```

For CellViT and TensorFlow, use Python 3.10. For GPU runs, select a PyTorch and torchvision build compatible with your CUDA environment. StarDist detection and the shared PyTorch classifier use separate interpreters. Configure `python` and `classifier_python` for that method in [config.json](config.json).

## Running a method

Set dataset and weight paths in [config.json](config.json). Relative paths use the repository root by default. Use `--config` to select a local configuration. The [method guide](USAGE.md) lists the training and inference commands, expected inputs and checkpoint sources.

Third-party code and licenses are under [third_party/](third_party/). To fetch the pinned TSFD source, run `python baselines/third_party/fetch_source.py tsfd`. The existing `python -m cellnura_release baseline` command also works as an alias for `python -m baselines`.

Run the comparison tests with `python -m unittest discover -s baselines/tests -v`.
