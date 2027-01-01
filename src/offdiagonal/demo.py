"""Synthetic support tickets with planted error patterns (spec section 14.3).

There is no real classifier here. Each ticket gets a correct label, and the "prediction" is
that label with a mistake added at a chosen rate. Because we choose the rates, we know which
patterns are real and can check whether Offdiagonal finds them.
"""

import csv
import hashlib
import io
import json
import random
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from offdiagonal.core.store import Run, Store
from offdiagonal.runs import run_config

N_ROWS = 3000
GROUP_ROWS = 120  # about 60 in the confirm half, enough to detect these error rates
BASE_ERROR_RATE = 0.10

DATA_FILE = "demo.csv"
TRUTH_FILE = "demo.truth.json"  # the answer key: for tests and benchmarks, never for tools

CHANNELS = ("email", "chat", "web form")
PRODUCTS = (
    "headphones",
    "keyboard",
    "desk lamp",
    "backpack",
    "coffee grinder",
    "monitor",
    "webcam",
    "office chair",
    "smart watch",
    "router",
    "speaker",
    "tablet",
)

# {p} is a product, {n} an order or invoice number, {a} an amount, {d} a number of days.
PROBLEMS = {
    "billing": (
        "I was charged twice for the {p}, and invoice {n} shows {a} dollars both times.",
        "The invoice {n} for my {p} lists the wrong tax amount.",
        "My card was billed {a} dollars but the {p} was advertised at a lower price.",
        "The discount code was not applied to the payment of {a} dollars for the {p}.",
        "I need a corrected invoice {n} with my company name for the {p} purchase.",
    ),
    "shipping": (
        "The {p} from order {n} was due {d} days ago and the parcel has not arrived.",
        "The tracking page for order {n} has not changed for {d} days.",
        "The courier left the parcel with my {p} at the wrong address, order {n}.",
        "Can the delivery of order {n} be moved to another day this week?",
        "Order {n} says delivered, but there is no parcel with a {p} at my door.",
    ),
    "returns": (
        "I would like to send back the {p} from order {n} because it does not suit me.",
        "How do I print a return label for the {p} I bought {d} days ago?",
        "I returned the {p} {d} days ago and am still waiting for the refund of {a} dollars.",
        "Please exchange the {p} in order {n} for a different colour.",
        "Is the {p} still inside the return window after {d} days?",
    ),
    "account": (
        "I cannot log in since I changed my password {d} days ago.",
        "Please update the email address on my profile, customer number {n}.",
        "The password reset link expired before I could use it, customer number {n}.",
        "I want to close my profile and delete my personal details, customer number {n}.",
        "My login was locked after {d} attempts and I need access again.",
    ),
    "technical": (
        "The {p} stops working after {d} minutes and has to be restarted.",
        "The {p} will not connect to wifi since the last firmware update.",
        "The app crashes whenever I try to pair the {p}, serial {n}.",
        "The {p} with serial {n} shows a blinking red light and does not turn on.",
        "The settings on my {p} reset themselves every {d} hours.",
    ),
    "general": (
        "Do you sell gift cards worth {a} dollars that work for a {p}?",
        "What are the opening hours of the store where I can see the {p}?",
        "Which {p} would you recommend for a budget of {a} dollars?",
        "Do you offer a student discount on the {p} for a group of {d}?",
        "Will the {p} be back in stock within {d} days?",
    ),
}
CATEGORIES = tuple(PROBLEMS)

# With a two-word product these are still five words or fewer.
SHORT = {
    "billing": (
        "{p} charged twice",
        "wrong price {p}",
        "{p} invoice missing",
        "overcharged for {p}",
    ),
    "shipping": ("where is my {p}", "{p} not delivered", "{p} parcel late", "track my {p}"),
    "returns": ("return {p} please", "refund for {p}", "exchange my {p}", "sending back {p}"),
    "account": ("can't register my {p}", "login for {p}", "{p} account locked", "unlink my {p}"),
    "technical": ("{p} not working", "{p} keeps crashing", "{p} won't start", "broken {p} help"),
    "general": ("{p} in stock?", "question about {p}", "got a {p}?", "{p} gift ideas"),
}

SPANISH = {
    "billing": "me cobraron dos veces {a} dólares en la factura {n}, ¿pueden corregirlo?",
    "shipping": "el pedido {n} no llegó y el envío lleva {d} días de retraso.",
    "returns": "quiero devolver el pedido {n} y recibir el reembolso de {a} dólares.",
    "account": "no puedo entrar en mi cuenta, número de cliente {n}, y olvidé la contraseña.",
    "technical": "el aparato con número de serie {n} se apaga después de {d} minutos.",
    "general": "¿tienen tarjetas de regalo de {a} dólares y cuál es el horario de la tienda?",
}

OPENINGS = ("Hello,", "Hi there,", "Good morning,", "Hi team,", "Dear support,")
CLOSINGS = (
    "Thanks for your help.",
    "Please let me know what to do next.",
    "I look forward to your reply.",
    "Could someone look into this?",
    "Thank you.",
)


@dataclass(frozen=True)
class Ticket:
    """A ticket before it has a prediction."""

    group: str
    text: str
    y_true: str
    y_wrong: str  # what the classifier says if it gets this one wrong


@dataclass(frozen=True)
class Row:
    id: str
    text: str
    y_true: str
    y_pred: str
    channel: str


@dataclass(frozen=True)
class Group:
    """One entry in the answer key. The rule uses the rule language in spec section 7."""

    name: str
    description: str
    rule: dict[str, str | int]
    error_rate: float
    is_decoy: bool
    row_ids: tuple[str, ...]


@dataclass(frozen=True)
class Truth:
    seed: int
    planted: bool
    base_error_rate: float
    groups: tuple[Group, ...]


@dataclass(frozen=True)
class Demo:
    rows: tuple[Row, ...]
    truth: Truth


def _fill(rng: random.Random, template: str) -> str:
    return template.format(
        p=rng.choice(PRODUCTS),
        n=rng.randint(10000, 99999),
        a=rng.randint(15, 400),
        d=rng.randint(2, 20),
    )


def _problem(rng: random.Random, category: str) -> str:
    return _fill(rng, rng.choice(PROBLEMS[category]))


def _ordinary(rng: random.Random, category: str, other: str) -> str:
    return f"{rng.choice(OPENINGS)} {_problem(rng, category)} {rng.choice(CLOSINGS)}"


def _short(rng: random.Random, category: str, other: str) -> str:
    return _fill(rng, rng.choice(SHORT[category]))


def _quoted(rng: random.Random, category: str, other: str) -> str:
    """The quoted ticket is about something else, which is what misleads the classifier."""
    return (
        f"{_ordinary(rng, category, other)}\n\n"
        f"----- Original message -----\n> {_problem(rng, other)}\n> Ticket closed by support."
    )


def _error_log(rng: random.Random, category: str, other: str) -> str:
    time = f"{rng.randint(0, 23):02}:{rng.randint(0, 59):02}"
    code = rng.choice((400, 403, 404, 500, 502, 503))
    return (
        f"{_problem(rng, category)} This is what I see:\n"
        f"{time}:07 [info] request started id={rng.randint(10000, 99999)}\n"
        f"{time}:09 [error] http status {code} at handler.js line {rng.randint(10, 900)}\n"
        f"{time}:09 [error] request failed, retry {rng.randint(1, 5)} of 5"
    )


def _transcript(rng: random.Random, category: str, other: str) -> str:
    return (
        "Agent: Thank you for calling, how can I help?\n"
        f"Customer: {_problem(rng, category)}\n"
        "Agent: Let me check that for you, one moment.\n"
        f"Customer: {rng.choice(('Okay.', 'Sure, thanks.', 'Yes, I can wait.'))}"
    )


def _spanish(rng: random.Random, category: str, other: str) -> str:
    closing = rng.choice(("Gracias.", "Muchas gracias.", "Un saludo."))
    return f"Hola, {_fill(rng, SPANISH[category])} {closing}"


type Writer = Callable[[random.Random, str, str], str]


@dataclass(frozen=True)
class GroupSpec:
    name: str
    description: str
    rule: dict[str, str | int]
    error_rate: float
    write: Writer


PATTERNS = (
    GroupSpec(
        "very_short",
        "Very short tickets",
        {"field": "word_count", "op": "lte", "value": 5},
        0.45,
        _short,
    ),
    GroupSpec(
        "quoted_ticket",
        "Tickets that quote an older ticket about something else",
        {"field": "text", "op": "contains", "value": "original message"},
        0.40,
        _quoted,
    ),
    GroupSpec(
        "error_log",
        "Tickets with a pasted error log",
        {"field": "text", "op": "contains", "value": "[error]"},
        0.35,
        _error_log,
    ),
    GroupSpec(
        "call_transcript",
        "Transcripts of phone calls",
        {"field": "text", "op": "contains", "value": "customer:"},
        0.35,
        _transcript,
    ),
)
# Looks like an obvious suspect, but is wrong no more often than ordinary tickets.
DECOY = GroupSpec(
    "spanish",
    "Tickets written in Spanish",
    {"field": "text", "op": "contains", "value": "hola"},
    BASE_ERROR_RATE,
    _spanish,
)
SPECIAL_GROUPS = (*PATTERNS, DECOY)

# The newer model has learned to read very short tickets, and has become bad at Spanish. All other
# tickets have the same error rate as before.
NEWER_RATES = {"very_short": 0.10, "spanish": 0.40}
SHARE_ANSWERED_AFRESH = 0.2


def _write_tickets(rng: random.Random) -> list[Ticket]:
    """Every text is unique, because a real classifier answers identical texts identically."""
    n_ordinary = N_ROWS - GROUP_ROWS * len(SPECIAL_GROUPS)
    plan: list[tuple[str, Writer, int]] = [("ordinary", _ordinary, n_ordinary)]
    plan += [(spec.name, spec.write, GROUP_ROWS) for spec in SPECIAL_GROUPS]

    tickets: list[Ticket] = []
    seen: set[str] = set()
    for group, write, count in plan:
        target = len(tickets) + count
        while len(tickets) < target:
            y_true, y_wrong = rng.sample(CATEGORIES, 2)
            text = write(rng, y_true, y_wrong)
            if text not in seen:
                seen.add(text)
                tickets.append(Ticket(group, text, y_true, y_wrong))
    rng.shuffle(tickets)
    return tickets


def generate(seed: int = 0, *, planted: bool = True, newer: bool = False) -> Demo:
    """Build the demo data in memory.

    With planted=False the tickets are the same, but every one has the same chance of being
    wrong. That chance is the planted data's average, so the two are equally accurate overall.

    newer=True gives the predictions of a second, newer model for the same tickets. It has one
    planted fix and one planted regression: see NEWER_RATES.
    """
    # Two separate streams, so that switching planting off changes the mistakes and not the texts.
    # These numbers only need to be repeatable, not secret, hence the noqa.
    text_rng = random.Random(f"{seed}/text")  # noqa: S311
    error_rng = random.Random(f"{seed}/errors")  # noqa: S311

    base = BASE_ERROR_RATE
    rates = {spec.name: spec.error_rate for spec in SPECIAL_GROUPS}
    if not planted:
        extra = sum(rate - BASE_ERROR_RATE for rate in rates.values())
        base += extra * GROUP_ROWS / N_ROWS
        rates = dict.fromkeys(rates, base)

    old_rates = {**rates, "ordinary": base}
    new_rates = {**old_rates, **(NEWER_RATES if planted else {})}
    newer_rng = random.Random(f"{seed}/newer")  # noqa: S311

    rows: list[Row] = []
    members: dict[str, list[str]] = {name: [] for name in rates}
    for number, ticket in enumerate(_write_tickets(text_rng), start=1):
        row_id = f"T-{number:04}"
        # Each ticket is its own coin flip, so group rates land near the target, not exactly on it.
        is_wrong = error_rng.random() < rates.get(ticket.group, base)
        if newer:
            is_wrong = _predict_again(
                newer_rng, is_wrong, old_rates[ticket.group], new_rates[ticket.group]
            )
        y_pred = ticket.y_wrong if is_wrong else ticket.y_true
        rows.append(Row(row_id, ticket.text, ticket.y_true, y_pred, text_rng.choice(CHANNELS)))
        if ticket.group in members:
            members[ticket.group].append(row_id)

    groups = tuple(
        Group(
            name=spec.name,
            description=spec.description,
            rule=spec.rule,
            error_rate=(new_rates if newer else rates)[spec.name],
            is_decoy=spec is DECOY,
            row_ids=tuple(members[spec.name]),
        )
        for spec in SPECIAL_GROUPS
    )
    return Demo(tuple(rows), Truth(seed, planted, base, groups))


def _predict_again(rng: random.Random, was_wrong: bool, old_rate: float, new_rate: float) -> bool:
    """Whether the newer model is wrong. Two models mostly fail on the same tickets, so it keeps
    the older one's answer, apart from some chance and what its new rate asks for."""
    if rng.random() < SHARE_ANSWERED_AFRESH:
        return rng.random() < new_rate
    if was_wrong:
        return rng.random() < min(new_rate / old_rate, 1)
    return rng.random() < max((new_rate - old_rate) / (1 - old_rate), 0)


def to_csv(demo: Demo) -> str:
    # Fixed line endings, so Windows and Linux produce identical data.
    file = io.StringIO(newline="")
    writer = csv.DictWriter(file, fieldnames=list(Row.__dataclass_fields__), lineterminator="\n")
    writer.writeheader()
    writer.writerows(asdict(row) for row in demo.rows)
    return file.getvalue()


def write_demo(folder: Path, seed: int = 0, *, planted: bool = True) -> Path:
    """Write the data and its answer key to a folder, and return the path of the data."""
    demo = generate(seed, planted=planted)
    folder.mkdir(parents=True, exist_ok=True)
    data_path = folder / DATA_FILE
    data_path.write_text(to_csv(demo), encoding="utf-8", newline="")
    truth = json.dumps(asdict(demo.truth), indent=2) + "\n"
    (folder / TRUTH_FILE).write_text(truth, encoding="utf-8", newline="\n")
    return data_path


def queue_demo_run(
    store: Store, seed: int = 0, *, newer: bool = False, compare_with: str | None = None
) -> Run:
    """Add a run with the demo data, ready for the worker.

    If the same data was already loaded with the same settings, return that run instead.
    """
    demo = generate(seed, newer=newer)
    sha256 = hashlib.sha256(to_csv(demo).encode("utf-8")).hexdigest()
    config = run_config(seed, compare_with)
    if existing := store.find_same_run(sha256, config):
        return existing

    rows = {
        "id": [row.id for row in demo.rows],
        "text": [row.text for row in demo.rows],
        "y_true": [row.y_true for row in demo.rows],
        "y_pred": [row.y_pred for row in demo.rows],
        "meta.channel": [row.channel for row in demo.rows],
    }
    name = "Demo tickets, newer model" if newer else "Demo tickets"
    return store.create_run(name, DATA_FILE, sha256, config, rows)
