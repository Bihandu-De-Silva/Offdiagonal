"""What the chat app says it can do. Not every one shows views, or can ask the user something."""

from typing import Any

from mcp.server.apps import EXTENSION_ID
from mcp.server.mcpserver import Context

AnyContext = Context[Any]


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
