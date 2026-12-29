"""Makes short pieces of dataset text safe to show. They come from a file nobody has checked."""

import unicodedata


def clean(text: str, limit: int) -> str:
    """One line of visible characters, at most `limit` long.

    Invisible characters (Unicode category C) could hide instructions from the user that the
    agent would still read.
    """
    spaced = " ".join(text.split())
    visible = "".join(char for char in spaced if not unicodedata.category(char).startswith("C"))
    return visible if len(visible) <= limit else visible[: limit - 1] + "…"
