"""Where the desktop extension starts. Its settings pass the allowed folders as arguments."""

import sys

from offdiagonal.cli import main

if __name__ == "__main__":
    sys.exit(main(["serve", *sys.argv[1:]]))
