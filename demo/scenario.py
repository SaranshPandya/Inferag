"""The made-up company: its policy, its cases, and the right answer to each case."""
import random
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

SOURCE = "store-policy"
POLICY_START = datetime(2026, 1, 1, tzinfo=timezone.utc)
CHANGE_DATE = datetime(2026, 4, 1, tzinfo=timezone.utc)
OLD_DAYS, NEW_DAYS = 60, 30


def policy(refund_days: int) -> str:
    return f"""\
# Refunds

Customers can return an item for a full refund within {refund_days} days of delivery.

Refunds are paid to the original payment method.

# Shipping

Shipping is free for orders of $50 or more. Smaller orders pay $6.

# Warranty

Every product has a warranty of 12 months from delivery.
"""


def _schema(**properties: str) -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": {name: {"type": kind} for name, kind in properties.items()},
        "required": list(properties),
        "additionalProperties": False,
    }


INSTRUCTIONS = (
    "You are a support agent for an online store. Decide the case using only the "
    "sources given. A limit such as 'within 10 days' includes day 10. "
)
# For each action: headings of the passages the agent looks up, instructions, output schema
ACTIONS = {
    "refund.decide": (
        "Refunds",
        INSTRUCTIONS + "Say whether the refund is approved, and the amount to refund in "
        "dollars: the full price if approved, otherwise 0.",
        _schema(approved="boolean", refund="number"),
    ),
    "shipping.quote": (
        "Shipping",
        INSTRUCTIONS + "Give the shipping fee in dollars.",
        _schema(fee="number"),
    ),
    "warranty.decide": (
        "Warranty",
        INSTRUCTIONS + "Say whether the product is still under warranty.",
        _schema(covered="boolean"),
    ),
}


def right_answer(case: Dict[str, Any], refund_days: int) -> Dict[str, Any]:
    if "days_since_delivery" in case:
        approved = case["days_since_delivery"] <= refund_days
        return {"approved": approved, "refund": case["price"] if approved else 0}
    if "order_total" in case:
        return {"fee": 0 if case["order_total"] >= 50 else 6}
    return {"covered": case["months_since_delivery"] <= 12}


def cases() -> List[Dict[str, Any]]:
    """200 cases, always the same ones, in order of time."""
    rng = random.Random(7)
    items = ["Desk lamp", "Backpack", "Headphones", "Kettle", "Running shoes",
             "Office chair", "Rain jacket", "Blender", "Keyboard", "Water bottle"]

    def moment(start: datetime, days: int) -> datetime:
        return start + timedelta(minutes=rng.randrange(days * 24 * 60))

    def refund(when, days):
        return "refund.decide", when, {
            "item": rng.choice(items), "price": rng.randrange(15, 240),
            "days_since_delivery": days,
        }

    result = [refund(moment(POLICY_START, 90), rng.randint(1, 90)) for _ in range(40)]
    # After the change: 30 refunds allowed by both rules, 31 only by the old, 19 by neither.
    for count, low, high in ((30, 1, 30), (31, 31, 60), (19, 61, 90)):
        result += [refund(moment(CHANGE_DATE, 60), rng.randint(low, high)) for _ in range(count)]
    for _ in range(40):
        result.append(("shipping.quote", moment(POLICY_START, 150), {
            "item": rng.choice(items), "order_total": rng.randrange(10, 120),
        }))
        result.append(("warranty.decide", moment(POLICY_START, 150), {
            "item": rng.choice(items), "months_since_delivery": rng.randint(1, 24),
        }))
    result.sort(key=lambda c: c[1])
    return [
        {"id": f"ticket-{1001 + i}", "action": action, "occurred_at": when, "input": case}
        for i, (action, when, case) in enumerate(result)
    ]
