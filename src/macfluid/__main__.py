"""Select the interactive dye viewer or a headless wind tunnel."""
from __future__ import annotations

import argparse
import sys

from .tunnel import add_arguments, run


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        from .tunnel_gui import main as gui_main

        return gui_main([])
    if args and args[0] == "dye":
        from .interactive import main as interactive_main

        return interactive_main(args[1:])
    if args and args[0] == "gui":
        from .tunnel_gui import main as gui_main

        return gui_main(args[1:])

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("dye", help="interactive dye viewer")
    commands.add_parser("gui", help="graphical launcher for all three modes")
    for mode, help_text in (
        ("wind-tunnel", "offline wind tunnel for a custom polygon"),
        ("airfoil", "offline NACA wind tunnel with an angle-of-attack sweep"),
    ):
        add_arguments(commands.add_parser(mode, help=help_text), airfoil=mode == "airfoil")
    options = parser.parse_args(args)
    try:
        output = run(options)
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
