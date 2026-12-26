from fastapi.testclient import TestClient
import cv2, numpy as np
from app import app
c = TestClient(app)
assert c.get("/").status_code == 200
for q, want in [("125*24", "3000"), ("Solve 2*x + 5 = 17", "6"), ("Differentiate x^3+4*x**2", "8*x"),
                ("Solve 4-Queens", "Q"), ("tower of hanoi 3", "A"), ("Calculate 10 and 1000 ohm's law", "0.01")]:
    a = c.post("/api/chat", data={"message": q}).json()
    print(q, "->", a["tool"], a["answer"][:70].replace("\n", " "))
    assert want in a["answer"], q
m = np.zeros((101, 101, 3), np.uint8)
for p, q in [((0, 20), (80, 20)), ((80, 20), (80, 80)), ((80, 80), (100, 80))]:
    cv2.line(m, p, q, (255, 255, 255), 13)
a = c.post("/api/chat", data={"message": "solve maze"}, files={"file": ("m.png", cv2.imencode(".png", m)[1].tobytes())}).json()
print(a["tool"], a["answer"]); assert a["image"]
a = c.post("/api/chat", data={"message": "hi"}).json(); print(a["answer"])
from nova.safe_parse import parse_expr
for bad in ['__import__("os")', "x.__class__", "9**9**9"]:
    try: parse_expr(bad); raise SystemExit("unsafe accepted: " + bad)
    except ValueError: pass
p = "530070000600195000098000060800060003400803001700020006060000280000419005000080079"
a = c.post("/api/chat", data={"message": "solve sudoku " + p}).json()
assert a["answer"].startswith("5 3 4 6 7 8 9 1 2"), a
print("ALL PASSED")
