"""``python -m aspo optimize [file] [-m MODEL] [--json]`` - optimize a prompt (M8 CLI).
``python -m aspo segment [file] [--json]`` (or no subcommand) - run the segmenter only."""

import sys


def main() -> None:
    args = sys.argv[1:]
    if args and args[0] == "optimize":
        from .optimizers import main as run
        run(args[1:])
    else:
        from .segmenter import main as run
        run(args[1:] if args and args[0] == "segment" else args)


if __name__ == "__main__":
    main()
