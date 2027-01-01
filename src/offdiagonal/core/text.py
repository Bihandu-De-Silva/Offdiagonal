"""Makes short pieces of dataset text safe to show, and evens texts out for comparing.

The texts come from a file nobody has checked.
"""

import re
import unicodedata

# Characters that show nothing, although Unicode doesn't count them as control or format
# characters. With 240 of the variation selectors, or with just two of any kind, someone can spell
# out a message that only a program reads.
INVISIBLE = frozenset(
    [
        *map(chr, range(0xE0100, 0xE01F0)),  # variation selectors
        *map(chr, range(0xFE00, 0xFE10)),  # and the first 16 of them
        *"\u180b\u180c\u180d\u180f",  # the ones for Mongolian
        "\u034f",  # combining grapheme joiner
        *"\u115f\u1160\u3164\uffa0",  # Hangul fillers, which count as letters
        *"\u17b4\u17b5",  # Khmer vowels that are never shown
        "\u2800",  # a Braille cell without dots
    ]
)
EMOJI_STYLE = "\ufe0f"  # asks for a coloured picture, as in a red heart


def clean(text: str, limit: int) -> str:
    """One line of visible characters, at most `limit` long.

    Invisible characters could hide instructions from the user that the agent would still read.
    """
    spaced = " ".join(text.split())
    visible = "".join(
        char
        for char, before in zip(spaced, " " + spaced, strict=False)
        if not is_invisible(char)
        # One of these after a symbol is ordinary. After letters it would be a hiding place.
        or (char == EMOJI_STYLE and unicodedata.category(before) == "So")
    )
    return visible if len(visible) <= limit else visible[: limit - 1] + "…"


def is_invisible(char: str) -> bool:
    return unicodedata.category(char).startswith("C") or char in INVISIBLE


def fold(text: str) -> str:
    """The form in which texts are compared, with capitals and spacing evened out.

    Rules match against this form and distinctive words are taken from it, so a word that is shown
    can be used in a rule as it is.
    """
    # casefold is lower() for comparing: it also treats the two small forms of the Greek sigma as
    # one. NFC joins a letter and a separate accent, which look the same on the screen.
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text.casefold()))
