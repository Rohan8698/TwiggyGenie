"""End-to-end verification of the web app flow: signup -> chat -> confirm -> track."""
import json, urllib.request, urllib.error, time

BASE = "http://127.0.0.1:8000"
EMAIL = f"flow{int(time.time())}@example.com"


def api(method, path, body=None, token=None):
    url = BASE + path
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
        headers={"Content-Type": "application/json"} | ({"Authorization": "Bearer " + token} if token else {}))
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode() or b"{}")


def chat_stream(text, session_id, token):
    req = urllib.request.Request(BASE + "/api/chat", data=json.dumps({"message": text, "session_id": session_id}).encode(),
        method="POST", headers={"Content-Type": "application/json", "Authorization": "Bearer " + token})
    with urllib.request.urlopen(req, timeout=30) as r:
        text_s = r.read().decode(errors="replace")
    blocks = text_s.split("\n\n")
    out = {"tools": [], "text": None, "session": None}
    for b in blocks:
        ev, data_ = None, ""
        for line in b.split("\n"):
            if line.startswith("event:"):
                ev = line[6:].strip()
            elif line.startswith("data:"):
                data_ += line[5:].strip()
        if not data_:
            continue
        d = json.loads(data_)
        if ev == "session":
            out["session"] = d["session_id"]
        elif ev == "tool_call":
            out["tools"].append((d["name"], d["args"], d["result"]))
        elif ev == "text":
            out["text"] = d
    return out


fails = 0


def check(name, cond):
    global fails
    print(("PASS" if cond else "FAIL"), name)
    if not cond:
        fails += 1


# 1. signup
status, data = api("POST", "/api/auth/signup", {
    "email": EMAIL, "password": "pass1234",
    "profile": {"diet": "nonveg", "allergens": [], "city": "Bengaluru", "budget": 1000, "address": "1st Main"},
})
check("signup 200", status == 200)
token = data["token"]
check("token returned", bool(token))

# 2. empty cart
st, c = api("GET", "/api/cart", token=token)
check("empty cart", st == 200 and c["items"] == [])

# 3. chat: order a non-veg dish under budget
out = chat_stream("order 2 chicken biryani under 800", None, token)
check("got text response", out["text"] is not None)
text = out["text"]
print("  assistant text:", str(text)[:200])
confirm = (
    text.get("confirmation_id") or text.get("pending_confirm")
    if isinstance(text, dict) else None
)
check("confirmation pending before ordering", bool(confirm))
session = out["session"]
check("session id present", bool(session))

# 4. confirm "yes"
out2 = chat_stream("yes", session, token)
text2 = out2["text"]
print("  confirm text:", str(text2)[:200])
placed = text2.get("order_id") if isinstance(text2, dict) else None
check("order placed", bool(placed))

# 5. track order
st, order = api("GET", "/api/orders/" + placed, token=token)
check("order fetch 200", st == 200)
check("order has state", bool(order.get("state")) if order else False)
print("  order state:", order.get("state") if order else None, "eta:", order.get("eta_minutes") if order else None)

# 6. cart cleared after order
st, c2 = api("GET", "/api/cart", token=token)
check("cart cleared after order", c2["items"] == [])

print("\nFailures:", fails)
raise SystemExit(1 if fails else 0)
