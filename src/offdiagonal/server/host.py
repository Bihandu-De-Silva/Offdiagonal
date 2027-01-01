"""What the chat app says it can do, and what the user lets it have.

Not every chat app shows views, or can ask the user something.
"""

import os
from typing import Any

from mcp.server.apps import EXTENSION_ID
from mcp.server.mcpserver import Context

AnyContext = Context[Any]

PUBLIC_DEMO = "OFFDIAGONAL_PUBLIC_DEMO"  # set by `offdiagonal serve-demo`, not by a user


def shows_views(ctx: AnyContext) -> bool:
    """Whether it can show the map. A text-only one, such as a terminal, can't."""
    capabilities = ctx.client_capabilities
    return bool(capabilities and EXTENSION_ID in (capabilities.extensions or {}))


def can_ask(ctx: AnyContext) -> bool:
    """Whether it can show the user a form. Claude Desktop can't, as of December 2026."""
    capabilities = ctx.client_capabilities
    asking = capabilities.elicitation if capabilities else None
    # An empty declaration means forms. One that names only `url` can open links, not forms.
    return asking is not None and (asking.form is not None or asking.url is None)


def may_share_text() -> bool:
    """On unless the user turned it off. A value we don't know is taken as off, to be safe."""
    setting = os.environ.get("OFFDIAGONAL_SHARE_TEXT", "")
    return setting.strip().lower() in ("", "true", "1", "yes", "on")


def is_public_demo() -> bool:
    """Whether strangers share this server, as in hosted.py. Then nobody may see a list of runs."""
    return bool(os.environ.get(PUBLIC_DEMO))
