"""Routing between agents.

Routes messages along the graph. When constructed with the runtime's agent
registry, delivery hands the message to the recipient agent via
``communicate()`` (Phase 2 local interaction, Section 9.1). This is the seam
for the similarity- and novelty-based routing from Sections 9.2 and 10.
"""

from __future__ import annotations

from typing import Any

from ach.core.types import Message
from ach.topology.graph import AgentGraph


class Router:
    """Routes messages from sender to receiver across the agent graph."""

    def __init__(self, graph: AgentGraph, agents: dict[str, Any] | None = None):
        self.graph = graph
        # Live agent registry (usually the runtime's agents dict, passed by
        # reference so it grows as agents are spawned).
        self.agents = agents if agents is not None else {}
        self.delivered: list[Message] = []

    def route(self, message: Message, recipients: dict[str, Any] | None = None) -> None:
        """Deliver ``message`` to the stated receiver.

        If no receiver is set, broadcast to all neighbors of the sender.
        Delivery records the message and hands it to live recipient agents,
        which fold it into their state (and therefore their next prompt).
        """
        if message.receiver is not None:
            targets = {message.receiver}
        else:
            targets = self.graph.neighbors(message.sender)

        for target in sorted(targets):
            agent = self.agents.get(target)
            if agent is not None:
                agent.communicate(message)
            self.delivered.append(message)
