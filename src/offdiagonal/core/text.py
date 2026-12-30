"""Makes short pieces of dataset text safe to show. They come from a file nobody has checked."""

import unicodedata

# 240 invisible characters, enough to spell out any hidden message.
VARIATION_SELECTORS = frozenset(chr(code) for code in range(0xE0100, 0xE01F0))


def clean(text: str, limit: int) -> str:
    """One line of visible characters, at most `limit` long.

    Invisible characters (Unicode category C, and the extra variation selectors) could hide
    instructions from the user that the agent would still read.
    """
    spaced = " ".join(text.split())
    visible = "".join(
        char
        for char in spaced
        if not unicodedata.category(char).startswith("C") and char not in VARIATION_SELECTORS
    )
    return visible if len(visible) <= limit else visible[: limit - 1] + "…"
