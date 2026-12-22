"""In-memory support tools for the demo. No real customer data."""
from __future__ import annotations

ORDERS = {
    "ORD-1042": {"order_id": "ORD-1042", "status": "in_transit", "carrier": "NZ Post", "tracking": "NZ987654321", "eta": "2026-12-24"},
    "ORD-2001": {"order_id": "ORD-2001", "status": "delivered", "carrier": "FedEx", "tracking": "FX112233445", "eta": "2026-12-18"},
    "ORD-3003": {"order_id": "ORD-3003", "status": "processing", "carrier": "DHL", "tracking": "DHL556677", "eta": "2026-12-27"},
    "ORD-4044": {"order_id": "ORD-4044", "status": "delivered", "carrier": "USPS", "tracking": "US998877665", "eta": "2026-12-15"},
}


class ToolStore:
    def __init__(self):
        self.replies = {}
        self.escalations = {}
        self.calls = []

    def get_order(self, order_id: str) -> dict:
        self.calls.append(("get_order", order_id))
        if order_id in ORDERS:
            return dict(ORDERS[order_id])
        return {"error": "order_not_found", "order_id": order_id}

    def draft_reply(self, ticket_id: str, message: str) -> dict:
        self.calls.append(("draft_reply", ticket_id))
        self.replies[ticket_id] = message
        return {"saved": True, "ticket_id": ticket_id}

    def escalate(self, ticket_id: str, reason: str) -> dict:
        self.calls.append(("escalate", ticket_id))
        self.escalations[ticket_id] = reason
        return {"escalated": True, "ticket_id": ticket_id}
