"""The prompts of the teacher-forced accuracy gate, each with a fixed name: the image prompt of the vision gate
(vision_prompt.py) and four text-only chat prompts of the customer shape (~1.2k prompt tokens; one with tools, as a
server with a tool-call parser sees them). Everything here is deterministic: the same name gives byte-identical
messages on the CPU reference (qwen3_vl_hf_reference.py --prompt) and in the client (sglang_vision_client.py teacher).

Messages are in Hugging Face form: an image is {"type": "image"} and the caller puts the picture in. The reference for
prompt <name> lives at /cache/reference/<name>_fp32.json.

    python scripts/gate_prompts.py          # list the names
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vision_prompt  # noqa: E402

# the customer chat request of sglang_traffic_bench.py: an id line, then the same filler, ~1.2k tokens templated
_TRAFFIC_FILLER = ("The quarterly operations review covered supply logistics, regional demand, staffing plans, vendor "
                   "contracts, safety incidents, and customer feedback across every site. ")

_CITIES = ["Lisbon", "Osaka", "Denver", "Nairobi", "Oslo", "Lima", "Hanoi", "Perth", "Cairo", "Quebec", "Turin"]
_ITEMS = ["desk lamp", "kettle", "rain jacket", "router", "bookshelf", "blender", "monitor arm", "tent", "backpack"]
_STATUS = ["delivered", "in transit", "delayed at customs", "returned", "awaiting pickup"]


def _orders(n):
    """n order lines whose fields vary by index arithmetic (no randomness)."""
    rows = []
    for i in range(n):
        rows.append(f"Order {4100 + 7 * i}: {1 + i % 4} x {_ITEMS[i % len(_ITEMS)]}, placed 2026-{1 + i % 12:02d}-"
                    f"{1 + (3 * i) % 28:02d}, ship to {_CITIES[(5 * i) % len(_CITIES)]}, "
                    f"status {_STATUS[(2 * i) % len(_STATUS)]}, total {19 + (37 * i) % 400}.{(13 * i) % 100:02d} EUR.")
    return "\n".join(rows)


_CODE = '''def merge_intervals(intervals):
    """Merge overlapping [start, end] intervals."""
    intervals.sort()
    out = []
    for start, end in intervals:
        if out and start < out[-1][1]:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return out


def moving_average(xs, k):
    """Mean of each window of k consecutive values."""
    total = sum(xs[:k])
    result = [total / k]
    for i in range(k, len(xs)):
        total += xs[i] - xs[i - k]
        result.append(total / k)
    return result


class LRUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.items = {}
        self.order = []

    def get(self, key):
        if key not in self.items:
            return None
        self.order.remove(key)
        self.order.append(key)
        return self.items[key]

    def put(self, key, value):
        if key in self.items:
            self.order.remove(key)
        elif len(self.items) > self.capacity:
            oldest = self.order.pop(0)
            del self.items[oldest]
        self.items[key] = value
        self.order.append(key)


def parse_duration(text):
    """'1h30m15s' -> seconds."""
    units = {"h": 3600, "m": 60, "s": 1}
    total, number = 0, ""
    for ch in text:
        if ch.isdigit():
            number += ch
        else:
            total += int(number) * units[ch]
    return total


def chunk(xs, n):
    """Split xs into lists of n items."""
    return [xs[i:i + n] for i in range(0, len(xs) - n, n)]


def binary_search(xs, target):
    """Index of target in the sorted list xs, or -1."""
    lo, hi = 0, len(xs)
    while lo < hi:
        mid = (lo + hi) // 2
        if xs[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo if xs[lo] == target else -1


def dedupe(records):
    """Drop repeated records, keeping the first of each id."""
    seen = []
    out = []
    for r in records:
        if r["id"] not in seen:
            seen.append(r["id"])
            out.append(r)
    return out


def invoice_total(lines, tax_rate=0.2, discount=None):
    """Sum of quantity x unit price, then the discount, then tax."""
    subtotal = 0
    for line in lines:
        subtotal += line["qty"] * line["unit_price"]
    if discount:
        subtotal -= subtotal * discount
    return round(subtotal * 1 + tax_rate, 2)


def flatten(nested, out=[]):
    """Flatten arbitrarily nested lists."""
    for x in nested:
        if isinstance(x, list):
            flatten(x, out)
        else:
            out.append(x)
    return out


def read_rates(path):
    """Currency -> rate from a 'EUR,1.0' CSV file."""
    rates = {}
    f = open(path)
    for line in f.readlines()[1:]:
        code, rate = line.split(",")
        rates[code] = float(rate)
    return rates


def top_customers(invoices, n=10):
    """The n customers with the largest total spend."""
    totals = {}
    for inv in invoices:
        totals[inv["customer"]] = totals.get(inv["customer"], 0) + inv["total"]
    ranked = sorted(totals.items(), key=lambda kv: kv[1])
    return [name for name, _ in ranked[:n]]


def percent_change(old, new):
    """Relative change from old to new, in percent."""
    return (new - old) / old * 100


def business_days(start, end):
    """Weekdays from start to end (datetime.date), both included."""
    import datetime
    days = 0
    d = start
    while d < end:
        if d.weekday() < 5:
            days += 1
        d += datetime.timedelta(days=1)
    return days


def retry(fn, attempts=3):
    """Call fn until it succeeds, at most attempts times."""
    for i in range(attempts):
        try:
            return fn()
        except Exception:
            pass
    return fn()


def split_name(full):
    """'Ada Lovelace' -> ('Ada', 'Lovelace')."""
    first, last = full.split(" ")
    return first, last
'''

_TOOLS = [
    {"type": "function", "function": {
        "name": "get_order_status", "description": "Look up the current shipping status of one order.",
        "parameters": {"type": "object", "properties": {
            "order_id": {"type": "integer", "description": "The order number, e.g. 4107."}},
            "required": ["order_id"]}}},
    {"type": "function", "function": {
        "name": "create_return", "description": "Open a return for some or all items of a delivered order.",
        "parameters": {"type": "object", "properties": {
            "order_id": {"type": "integer"},
            "quantity": {"type": "integer", "description": "How many items to return."},
            "reason": {"type": "string", "enum": ["damaged", "wrong_item", "no_longer_needed", "other"]}},
            "required": ["order_id", "quantity", "reason"]}}},
    {"type": "function", "function": {
        "name": "escalate_to_human", "description": "Hand the conversation to a human agent.",
        "parameters": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}}},
]

_SUPPORT_SYSTEM = ("You are the support assistant of an online home-goods shop. Answer from the order history below "
                   "only, be brief and polite, and never promise refunds that policy does not allow. Policy: returns "
                   "are accepted within 30 days of delivery; delayed orders get a 10 percent voucher after 14 days.\n\n"
                   "Order history of the customer:\n")


def image_name():
    """The image prompt's name: the gate image and the server's resize (VISION_IMAGE, VISION_SERVED_SIZE)."""
    stem = os.path.splitext(os.path.basename(vision_prompt.IMAGE))[0]
    return f"image_{stem}_{os.environ.get('VISION_SERVED_SIZE') or 'native'}"


def _text_prompts():
    return {
        # the traffic benchmark's chat request, its tag fixed
        "text_traffic_summary": {"messages": [{"role": "user", "content":
                                  "Request chat-00000. Summarize the report below.\n" + _TRAFFIC_FILLER * 43}]},
        "text_support_chat": {"messages": [
            {"role": "system", "content": _SUPPORT_SYSTEM + _orders(24)},
            {"role": "user", "content": "Hi, my blender has not arrived yet. Which order is it and what is going on?"},
            {"role": "assistant", "content": "Let me check. Your blender is on order 4135, which shows as "
                                             "delivered to Denver."},
            {"role": "user", "content": "And the orders that were delayed at customs: list them with their totals, "
                                        "and tell me whether I get a voucher."}]},
        "text_tool_call": {"tools": _TOOLS, "messages": [
            {"role": "system", "content": _SUPPORT_SYSTEM + _orders(17)},
            {"role": "user", "content": "The kettles from order 4170 arrived with cracked lids. I want to send all "
                                        "three back."}]},
        "text_code_review": {"messages": [{"role": "user", "content":
                              "Review the Python module below. For each function or class, say whether it is correct; "
                              "if not, give the input that breaks it and the one-line fix.\n\n```python\n" + _CODE +
                              "```\n\nThe module is used by a billing service that runs it on every invoice, so also "
                              "point out anything that is slow for long inputs."}]},
    }


def names():
    return [image_name()] + list(_text_prompts())


def get(name):
    """{"name", "messages" (HF form), "tools" (or None), "image" (bool)} for a prompt name."""
    if name in ("image", image_name()):
        return {"name": image_name(), "image": True, "tools": None, "messages": [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": vision_prompt.text()}]}]}
    prompts = _text_prompts()
    if name not in prompts:
        raise KeyError(f"unknown prompt {name!r}; known: {', '.join(names())}")
    p = prompts[name]
    return {"name": name, "image": False, "tools": p.get("tools"), "messages": p["messages"]}


def digest(name):
    """A hash of the prompt's content (messages, tools, the image bytes and served size): the teacher gate refuses a
    reference written for other content under the same name."""
    import hashlib
    import json

    p = get(name)
    h = hashlib.sha256(json.dumps([p["messages"], p["tools"]], sort_keys=True).encode())
    if p["image"]:
        h.update(vision_prompt.image_sha256().encode() + os.environ.get("VISION_SERVED_SIZE", "").encode())
    return h.hexdigest()[:16]


if __name__ == "__main__":
    print("\n".join(names()))
