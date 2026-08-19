"""Routing between agents.

Phase 1 routes messages along static edges in the graph. Placeholder for the
similarity- and novelty-based routing from Sections 9 and 10.
"""

from __future__ import annotations

from typing import Any

from ach.core.types import Message
from ach.topology.graph import AgentGraph


class Router:
    """Routes messages from sender to receiver across the agent graph."""

    def __init__(self, graph: AgentGraph):
        self.graph = graph
        self.delivered: list[Message] = []

    def route(self, message: Message, recipients: dict[str, Any] | None = None) -> None:
        """Deliver ``message`` to the stated receiver.

        If no receiver is set, broadcast to all neighbors of the sender.
        """
        if message.receiver is not None:
            targets = {message.receiver}
        else:
            targets = self.graph.neighbors(message.sender)

        for _target in targets:
            self.delivered.append(message)
