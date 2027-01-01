"""Describes a group of rows and compares it with the rest of the explore half (spec section 6.4).

Nothing here may look at the confirm half. Whatever is described here gets turned into a
hypothesis, and that has to be tested on rows that played no part in it.

Every difference has a size from 0 to 1, so that words, numbers and categories fit in one ranking.
For a word, a category or a yes/no it is the gap between two shares: in 90% of the group and 20%
of the rest gives 0.7. For a number it is Cliff's delta: take a random row from each side, and see
how much more often one is the larger than the other. For a yes/no the two are the same thing.
"""

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from offdiagonal.core.features import Rows, field_kinds, find_links, item_names, numeric_values
from offdiagonal.core.loading import WITHOUT_SPACES
from offdiagonal.core.split import item_keys, normalise
from offdiagonal.core.summary import MAX_LABEL, Confusion
from offdiagonal.core.text import clean, fold

MAX_EXAMPLE = 300

MIN_SIZE = 0.15  # smaller differences are common and explain little
# How many standard errors a difference must be away from zero. This is strict because thousands
# of words are compared, and some of them always differ by chance.
MIN_Z = 4.0
# Fewer rows than this say too little, and a word or value in so few could point to one person
# (spec section 12.2).
MIN_ROWS = 5
MAX_DIFFERENCES = 10

WORD = re.compile(r"[^\W\d_]\w+")  # two or more characters, starting with a letter
UNSPACED = re.compile(f"{WITHOUT_SPACES.pattern}+")
MAX_WORD = 30
WORDS_TOGETHER = 8  # at most this many words in one difference
SAME_ROWS = 0.9  # words that share this much of their rows count as one difference


@dataclass(frozen=True)
class Tally:
    n_rows: int
    n_errors: int


@dataclass(frozen=True)
class Example:
    row: int  # for us, never for the agent: it says where in the file the row is
    text: str
    y_true: str
    y_pred: str
    is_error: bool


@dataclass(frozen=True)
class Difference:
    """One way in which the group is unlike the rest of the explore half."""

    field: str  # a field of the rule language
    measure: Literal["share", "median", "mean"]
    values: tuple[str, ...]  # the words, found in mostly the same rows, or the category
    inside: float
    outside: float
    size: float


@dataclass(frozen=True)
class Contrast:
    inside: Tally
    outside: Tally  # the rest of the explore half
    differences: tuple[Difference, ...]  # largest first
    confusions: tuple[Confusion, ...]  # inside the group, most common first
    examples: tuple[Example, ...]


def describe_group(
    rows: Rows,
    group: NDArray[np.bool_],
    confirm: NDArray[np.bool_],
    seed: int,
    n_examples: int,
) -> Contrast:
    """Describe the explore rows of a group. `rows` holds all columns of the run."""
    y_true, y_pred = rows["y_true"], rows["y_pred"]
    is_error = np.array(y_true) != np.array(y_pred)
    inside, outside = group & ~confirm, ~group & ~confirm

    confusions = Counter(
        (y_true[row], y_pred[row]) for row in np.flatnonzero(inside & is_error).tolist()
    )
    return Contrast(
        inside=_tally(inside, is_error),
        outside=_tally(outside, is_error),
        differences=find_differences(rows, inside, outside),
        confusions=tuple(
            Confusion(clean(true, MAX_LABEL), clean(pred, MAX_LABEL), count)
            for (true, pred), count in sorted(
                confusions.items(), key=lambda item: (-item[1], item[0])
            )
        ),
        examples=tuple(
            Example(
                row=row,
                text=clean(item_names(rows)[row], MAX_EXAMPLE),
                y_true=clean(y_true[row], MAX_LABEL),
                y_pred=clean(y_pred[row], MAX_LABEL),
                is_error=bool(is_error[row]),
            )
            for row in choose_examples(item_keys(rows), inside, is_error, seed, n_examples)
        ),
    )


def find_differences(
    rows: Rows, inside: NDArray[np.bool_], outside: NDArray[np.bool_]
) -> tuple[Difference, ...]:
    """What sets the rows inside apart from the rows outside, largest difference first."""
    places = np.flatnonzero(inside | outside).tolist()
    is_inside = inside[places]
    if min(is_inside.sum(), (~is_inside).sum()) < MIN_ROWS:
        return ()

    # From here on, only the rows to compare exist. Held-out rows can't slip in any more.
    kinds = field_kinds(rows)
    rows = {name: [values[place] for place in places] for name, values in rows.items()}
    links = find_links(rows)
    found = _word_differences(rows["text"], is_inside) if "text" in rows else []
    for field, kind in kinds.items():
        if links.get(field) == "errors":
            continue  # it would only say again that the rows are wrong
        if kind == "category":
            found += _category_differences(field, rows[field], is_inside)
        elif kind != "text":
            found += _number_differences(field, kind == "yes_no", rows, is_inside)
    # The names settle ties, so the order never changes between calls.
    found.sort(key=lambda item: (-item.size, item.field, item.values))
    return tuple(found[:MAX_DIFFERENCES])


def _word_differences(texts: Sequence[str], is_inside: NDArray[np.bool_]) -> list[Difference]:
    """Words that are more common in the group, by smoothed log-odds (see _is_clear)."""
    n_inside, n_outside = int(is_inside.sum()), int((~is_inside).sum())
    counts = [Counter(_words(text)) for text in texts]
    rows_inside: Counter[str] = Counter()  # in how many rows, not how many times
    rows_outside: Counter[str] = Counter()
    times_inside: Counter[str] = Counter()
    for count, here in zip(counts, is_inside.tolist(), strict=True):
        (rows_inside if here else rows_outside).update(count.keys())
        if here:
            times_inside.update(count)

    sizes: dict[str, float] = {}
    for word, n_with in rows_inside.items():
        size = n_with / n_inside - rows_outside[word] / n_outside
        if (
            size >= MIN_SIZE
            and n_with + rows_outside[word] >= MIN_ROWS
            and _is_clear(n_with, n_inside, rows_outside[word], n_outside)
        ):
            sizes[word] = size

    # A phrase or a pasted block brings all its words along. They are one difference, not many.
    groups: list[tuple[set[int], list[str]]] = []
    # Of the words that differ as much, the ones used most often in the group come first.
    for word in sorted(sizes, key=lambda word: (-sizes[word], -times_inside[word], word)):
        found_in = {row for row, count in enumerate(counts) if word in count}
        for rows_of_first, words in groups:
            if len(found_in & rows_of_first) >= SAME_ROWS * len(found_in | rows_of_first):
                words.append(word)
                break
        else:
            if len(groups) < MAX_DIFFERENCES:
                groups.append((found_in, [word]))
    return [
        Difference(
            field="text",
            measure="share",
            values=tuple(words[:WORDS_TOGETHER]),
            inside=rows_inside[words[0]] / n_inside,
            outside=rows_outside[words[0]] / n_outside,
            size=sizes[words[0]],
        )
        for _, words in groups
    ]


def _words(text: str) -> list[str]:
    """The words of a text, as a rule would match them.

    Where a language has no spaces between words, every pair of neighbouring characters counts as
    a word, which is a common stand-in.
    """
    folded = fold(text)
    words = [word for word in WORD.findall(UNSPACED.sub(" ", folded)) if len(word) <= MAX_WORD]
    for run in UNSPACED.findall(folded):
        words += [first + second for first, second in pairwise(run)]
    return words


def _category_differences(
    field: str, values: Sequence[str | None], is_inside: NDArray[np.bool_]
) -> list[Difference]:
    """Values that are more common in the group. Rows without a value are left out."""
    inside: Counter[str] = Counter()
    outside: Counter[str] = Counter()
    for value, here in zip(values, is_inside.tolist(), strict=True):
        if value is not None:
            (inside if here else outside)[value] += 1
    n_inside, n_outside = inside.total(), outside.total()
    if not n_inside or not n_outside:
        return []
    return [
        Difference(field, "share", (clean(value, MAX_LABEL),), share, share_outside, size)
        for value, n_with in inside.items()
        if (size := (share := n_with / n_inside) - (share_outside := outside[value] / n_outside))
        >= MIN_SIZE
        and n_with + outside[value] >= MIN_ROWS
        and _is_clear(n_with, n_inside, outside[value], n_outside)
    ]


def _number_differences(
    field: str, is_yes_no: bool, rows: Rows, is_inside: NDArray[np.bool_]
) -> list[Difference]:
    """A number or yes/no that is higher or lower in the group. Missing values are left out."""
    values = numeric_values(rows, field)
    inside, outside = (values[side & ~np.isnan(values)] for side in (is_inside, ~is_inside))
    n_inside, n_outside = len(inside), len(outside)
    if not n_inside or not n_outside:
        return []

    # The Mann-Whitney test: rank all values together, and compare the ranks of the two sides.
    # Equal values share the average of their ranks.
    _, which, times = np.unique(
        np.concatenate([inside, outside]), return_inverse=True, return_counts=True
    )
    ranks = (np.cumsum(times) - (times - 1) / 2)[which]
    n = n_inside + n_outside
    delta = (ranks[:n_inside].mean() - ranks[n_inside:].mean()) * 2 / n
    variance = (n + 1 - (times**3 - times).sum() / (n * (n - 1))) / (3 * n_inside * n_outside)
    if abs(delta) < MIN_SIZE or abs(delta) < MIN_Z * np.sqrt(variance):
        return []

    measure, average = ("share", np.mean) if is_yes_no else ("median", np.median)
    if not is_yes_no and np.median(inside) == np.median(outside):
        # For example, most rows of both sides have no question mark, but the group has more.
        measure, average = "mean", np.mean
    return [
        Difference(
            field, measure, (), float(average(inside)), float(average(outside)), abs(float(delta))
        )
    ]


def _is_clear(with_inside: int, n_inside: int, with_outside: int, n_outside: int) -> bool:
    """Whether the log-odds of being inside differ by more than chance easily explains.

    Adding a half to every count is the smoothing. Without it, a word that never occurs outside
    would have infinite odds, however few rows it is in.
    """
    cells = np.array(
        [
            [with_inside, n_inside - with_inside],
            [with_outside, n_outside - with_outside],
        ]
    )
    log_odds = np.log(cells + 0.5) @ np.array([1, -1])
    standard_error = np.sqrt((1 / (cells + 0.5)).sum())
    return bool(log_odds[0] - log_odds[1] >= MIN_Z * standard_error)


def _tally(rows: NDArray[np.bool_], is_error: NDArray[np.bool_]) -> Tally:
    return Tally(int(rows.sum()), int((rows & is_error).sum()))


def choose_examples(
    texts: Sequence[str],
    inside: NDArray[np.bool_],
    is_error: NDArray[np.bool_],
    seed: int,
    wanted: int,
) -> list[int]:
    """Pick errors and correct rows in turn, so that a shorter list is still a mix of both.

    With only errors to look at, anything the whole group shares would seem to be the cause. The
    correct rows show what is not. The choice is random, because the first rows of a file are
    often alike, and the seed makes it the same each time.
    """
    shuffled: list[int] = np.random.default_rng(seed).permutation(np.flatnonzero(inside)).tolist()
    seen: set[str] = set()
    errors: list[int] = []
    correct: list[int] = []
    for row in shuffled:
        kind = errors if is_error[row] else correct
        text = normalise(texts[row])
        if len(kind) == wanted or text in seen:  # a second copy would teach nothing new
            continue
        seen.add(text)
        kind.append(row)

    chosen: list[int] = []
    while len(chosen) < wanted and (errors or correct):
        chosen += [kind.pop(0) for kind in (errors, correct) if kind]
    return chosen[:wanted]
