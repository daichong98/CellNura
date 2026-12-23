"""Command-line entry points for CellNura."""
import argparse
import importlib
import sys

from . import __version__


COMMANDS = {
    "features": ".features",
    "train": ".training",
    "infer": ".inference",
    "baseline": "baselines.cli",  # Keep the original command as an alias.
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description="CellNura nucleus classification")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("command", choices=COMMANDS)
    if not argv:
        parser.print_help()
        return 0
    args = parser.parse_args(argv[:1])
    module = importlib.import_module(COMMANDS[args.command], __package__)
    return module.main(argv[1:])
