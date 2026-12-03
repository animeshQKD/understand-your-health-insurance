"""
demo_checks.py - the checks of Phase 0 on a synthetic policy (tests/conftest.py), with no model and no
network. Run:  python demo_checks.py
It prints the report and also writes it to demo_output.txt (UTF-8), to send back.
"""
import sys

sys.path.insert(0, "tests")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")      # ₹ and − on a Windows console

from calculator import calculate          # noqa: E402
from checks import check                  # noqa: E402
from conftest import POLICY               # noqa: E402

QUESTION = "What is the room-rent limit, and how much would I pay myself for a ₹6,000-a-day room?"
CALLS = [{"name": "calculate", "args": {"expression": e}, "result": calculate(e)}
         for e in ("percent_of(1, 500000)", "6000 - 5000")]
RIGHT = """Room rent is paid up to 1% of the sum insured per day [D1-p4-1]. Your sum insured is ₹5,00,000 [D1-p2-1], so the limit is ₹5,000 a day.
For a ₹6,000-a-day room, you would pay ₹1,000 a day yourself.

Conditions and exclusions found:
1. Cataract is not covered in the first 24 months [D1-p5-1].
2. Under clause 4.2, Plan A (age 18 to 45) pays a co-payment of 10% [D1-p3-1]."""
WRONG = """Your sum insured is ₹6 lakh [D1-p2-1].
Cataract is not covered in the first 3 years [D1-p5-1].
Under clause 4.3, Plan A pays a co-payment of 20% [D1-p3-1]."""

lines = []
for title, answer, calls in (("A right answer", RIGHT, CALLS), ("A wrong answer", WRONG, [])):
    lines += [f"=== {title}", answer, "", check(answer, POLICY, QUESTION, calls).to_text(), ""]
report = "\n".join(lines)
print(report)
with open("demo_output.txt", "w", encoding="utf-8") as f:
    f.write(report + "\n")
