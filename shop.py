"""A made-up shop with 30 orders, and the two tools that work on it."""
import json
import random

PRODUCTS = {"desk lamp": 3450, "notebook": 650, "office chair": 14900, "monitor arm": 8900, "pen set": 1200,
            "footrest": 4200, "keyboard": 7900, "cable tray": 1850, "whiteboard": 5600, "headset": 6400}
CARRIERS = ["DHL", "Royal Mail", "Evri"]
STATUSES = ["processing", "shipped", "delivered"]


def build_orders() -> dict[str, dict]:
    pick = random.Random(7)
    orders = {}
    for number in range(1001, 1031):
        items = [{"product": name, "quantity": pick.randint(1, 3), "unit_price_pence": PRODUCTS[name]}
                 for name in pick.sample(sorted(PRODUCTS), pick.randint(1, 4))]
        orders[str(number)] = {
            "order_id": str(number),
            "status": pick.choice(STATUSES),
            "carrier": pick.choice(CARRIERS),
            "items": items,
            "total_pence": sum(item["quantity"] * item["unit_price_pence"] for item in items),
            "warehouse": pick.choice(["Leeds", "Reading"]),
            "gift_note": pick.choice([None, "Happy birthday!", "Thank you for everything."]),
        }
    return orders


ORDERS = build_orders()

GET_ORDER = {
    "name": "get_order",
    "description": "Look up one order of the shop by its number. Returns a JSON object with order_id, status "
                   "(processing, shipped or delivered), carrier, items, total_pence, warehouse and gift_note. "
                   "Prices are in pence.",
    "input_schema": {
        "type": "object",
        "properties": {"order_id": {"type": "string", "description": "The order number, such as 1001"}},
        "required": ["order_id"],
        "additionalProperties": False,
    },
}

REFUND_ORDER = {
    "name": "refund_order",
    "description": "Pay back an order of the shop.",
    "input_schema": {
        "type": "object",
        "properties": {
            "order_id": {"type": "string", "description": "The order number, such as 1001"},
            "amount_pence": {"type": "integer", "description": "How much to pay back, in pence"},
            "reason": {"type": "string", "enum": ["damaged", "lost_in_post", "wrong_item"],
                       "description": "Why the order is paid back"},
        },
        "required": ["order_id", "amount_pence", "reason"],
        "additionalProperties": False,
    },
}


HISTORY = [f"2026-12-{day:02} {hour:02}:15 parcel scanned, conveyor {day % 7}, operator {hour * 31}, no damage seen"
           for day in range(1, 11) for hour in (6, 12, 18)]
GET_ORDER_WITH_HISTORY = GET_ORDER | {
    "description": GET_ORDER["description"] + " Also returns history, a list with every scan of the parcel."}


def get_order(order_id: str, history: bool = False) -> str:
    order = ORDERS.get(order_id)
    if order and history:
        order = order | {"history": HISTORY}
    return json.dumps(order) if order else f"There is no order {order_id}. Orders run from 1001 to 1030."


def openai_format(tool: dict, **extra) -> dict:
    """The same definition with the field names that OpenAI's Chat Completions API uses."""
    return {"type": "function", "function": {"name": tool["name"], "description": tool["description"],
                                             "parameters": tool["input_schema"], **extra}}
