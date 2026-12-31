"""Tool writing the current NDSL configuration to a yaml file (`ndsl-save-config`).

This is a thin wrapper around `NDSL_CONFIG.save()`: it writes the in-memory
(resolved) configuration, i.e. the defaults plus the ambient yaml file plus the
environment variable overrides. Run it from a neutral directory (no
`ndsl_config.yaml`, no `NDSL_*` environment variables) to obtain a file holding
the pure defaults.

Note that importing `ndsl` resolves the ambient configuration first: if the
ambient yaml file declares a wrong `version`, the import raises a `ValueError`
before this tool can run — fix that file first (or run the tool from a
directory without one).
"""

import argparse
import sys
from pathlib import Path

from ndsl.config import NDSL_CONFIG
from ndsl.internal.config_helpers import DEFAULT_CONFIG_FILENAME


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Write the current NDSL configuration to a yaml file."
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=None,
        help=f"Output file (default: ./{DEFAULT_CONFIG_FILENAME}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the output file if it already exists.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    path = Path(args.path) if args.path else Path.cwd() / DEFAULT_CONFIG_FILENAME
    if path.exists() and not args.force:
        sys.exit(f"'{path}' already exists: pass --force to overwrite it.")
    NDSL_CONFIG.save(path)
    print(f"NDSL configuration written to '{path}'.")


if __name__ == "__main__":
    main()
