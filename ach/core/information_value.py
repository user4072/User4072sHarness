"""Information value of communication (Section 29).

Communication is not free. A message is useful when it reduces uncertainty
or changes a decision; otherwise it is pure overhead. The conceptual metric
is

    Value(message) = Expected Improvement - Communication Cost

where the expected improvement is approximated by the uncertainty the message
resolves (or 1.0 when it demonstrably flips the final decision). A message is
worth sending only when its value is positive, which encourages selective
communication instead of broadcasting everything.
"""

from __future__ import annotations


def information_value(
    expected_improvement: float, communication_cost: float = 0.0
) -> float:
    """Value of one message (Section 29).

    ``expected_improvement`` is the uncertainty the message resolves (in
    [0, 1], or 1.0 for a message that flips the final decision). A message
    pays for itself only when the returned value is positive.
    """
    if communication_cost < 0:
        raise ValueError("communication_cost must be non-negative")
    return expected_improvement - communication_cost


def is_useful(expected_improvement: float, communication_cost: float = 0.0) -> bool:
    """Whether a message with this value is worth sending."""
    return information_value(expected_improvement, communication_cost) > 0.0
