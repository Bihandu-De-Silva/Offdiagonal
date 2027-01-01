"""What select_rows, save_selection and the tools that read a selection share."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from offdiagonal.core.features import field_kinds, find_links
from offdiagonal.core.rules import InvalidRuleError, Rule, parse_rule
from offdiagonal.core.selection import rows_in_region
from offdiagonal.core.store import Origin, Selection, Store
from offdiagonal.server.errors import tool_error


def read_rule(store: Store, run_id: str, rule: object, rows: Mapping[str, Sequence[Any]]) -> Rule:
    """Check a rule from the agent against the fields of a run. `rows` holds all its columns."""
    confirm = store.load_split(run_id).confirm
    # Only explore rows, so that a refusal says nothing about the held-out ones.
    explore = {
        name: [value for value, held_out in zip(values, confirm, strict=True) if not held_out]
        for name, values in rows.items()
    }
    try:
        return parse_rule(rule, field_kinds(rows), find_links(explore))
    except InvalidRuleError as error:
        raise tool_error("INVALID_RULE", str(error)) from None


def find_group(
    store: Store, run_id: str, region: dict[str, Any], rows: Mapping[str, Sequence[Any]]
) -> NDArray[np.bool_]:
    """The rows in a region, in both halves of the run: whoever calls this keeps only one."""
    return rows_in_region(region, rows, store.load_arrays(run_id, "coords")["xy"])


def save_region(
    store: Store,
    run_id: str,
    region: dict[str, Any],
    rows: Mapping[str, Sequence[Any]],
    origin: Origin,
    hint: str,
) -> Selection:
    """Count the explore rows in a region and save it. `hint` says what to do if there are none."""
    selected = find_group(store, run_id, region, rows) & ~store.load_split(run_id).confirm
    if not selected.any():
        # The same words for a cluster that doesn't exist and one with only confirm rows.
        raise tool_error("EMPTY_SELECTION", f"no rows there. {hint}")
    is_error = np.array(rows["y_true"]) != np.array(rows["y_pred"])
    return store.create_selection(
        run_id,
        region,
        origin,
        n_rows=int(selected.sum()),
        n_errors=int((selected & is_error).sum()),
    )
