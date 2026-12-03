"""
calculator.py - the only place where an amount is worked out (the project-1 rule: the model never
computes a number; a tool does).

The model calls  calculate(expression)  with plain numbers copied from the document or the question:

    calculate("6000 - 5000")                -> 1,000
    calculate("percent_of(1, 500000)")      -> 5,000   (1% of 5,00,000)
    calculate("percent_of(10, 48000)")      -> 4,800   (a 10% co-payment on a claim of 48,000)

and quotes the result. The tool result carries the working in words and in Indian digit grouping, so the
app can show it under the answer, and checks.py can test that every number the calculator was given is in
the document or the question (calculator_inputs_check).

Allowed: numbers without thousands separators (500000, 12.5), + - * / and brackets, and the functions
percent_of(p, x) = p% of x, min(...), max(...), round(x, digits). The whole expression may also be
written "1% of 500000" (or "1% of (6000 - 5000)"): it is read as percent_of(1, 500000), because gpt-oss
writes it that way (measured 2026-11-23). Not allowed: names, powers, anything
else; the error message says what to change, so the model can call again.

Arithmetic is exact (decimal.Decimal), so 0.1 + 0.2 is 0.3.
"""
import ast
import re
from decimal import ROUND_HALF_UP, Decimal, DivisionByZero, InvalidOperation, localcontext

FILES_VERSION = "2026-11-23a"

MAX_CHARS = 200
_OPS = {ast.Add: "+", ast.Sub: "−", ast.Mult: "×", ast.Div: "÷"}
_FUNCS = ("percent_of", "min", "max", "round")
_PERCENT_OF = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(?:%|per\s?cent)\s+of\s+(.+?)\s*$", re.I)


# What the model is told about the tool (the agent of Phase 1 and hf_models.py --test use the same text).
TOOL_DESCRIPTION = ("Work out an amount exactly; never do arithmetic yourself. Give one expression with plain "
                    "numbers copied from the document or the question, without commas or currency signs. "
                    "Examples: 'percent_of(1, 500000)' is 1% of 5,00,000; '6000 - 5000'; "
                    "'min(48000, 500000)'. Allowed: + - * / ( ), percent_of(p, x), min, max, round(x, digits).")


class CalcError(ValueError):
    """An expression the calculator does not accept; the message is written for the model."""


def _dec(x) -> Decimal:
    return x if isinstance(x, Decimal) else Decimal(str(x))


def format_indian(value, places: int = 2) -> str:
    """Digits grouped the Indian way: 500000 -> '5,00,000', 1234567.5 -> '12,34,567.50'.
    Whole numbers get no decimals; others get `places` decimals (rounded half up)."""
    d = _dec(value)
    neg = d < 0
    d = abs(d)
    if d == d.to_integral_value():
        whole, frac = str(int(d)), ""
    else:
        q = d.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
        whole, frac = f"{q:f}".split(".")
        frac = "." + frac
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        whole = ",".join(groups + [tail])
    return ("-" if neg else "") + whole + frac


def _plain(value: Decimal):
    """The value as an int when whole, else a float rounded to 2 decimals (for JSON and traceground)."""
    if value == value.to_integral_value():
        return int(value)
    return float(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


class _Eval:
    def __init__(self):
        self.inputs = []          # every number literal of the expression, in order (Decimal)
        self.steps = []           # the working, one line per operation

    def run(self, node):
        if isinstance(node, ast.Expression):
            return self.run(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise CalcError("only numbers are allowed")
            d = _dec(node.value)
            self.inputs.append(d)
            return d
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = self.run(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            a, b = self.run(node.left), self.run(node.right)
            if isinstance(node.op, ast.Add):
                r = a + b
            elif isinstance(node.op, ast.Sub):
                r = a - b
            elif isinstance(node.op, ast.Mult):
                r = a * b
            else:
                if b == 0:
                    raise CalcError("division by zero")
                r = a / b
            self.steps.append(f"{format_indian(a)} {_OPS[type(node.op)]} {format_indian(b)} = {format_indian(r)}")
            return r
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
            if node.keywords:
                raise CalcError("give the function's arguments without names")
            if node.func.id == "round" and len(node.args) == 2 and not isinstance(node.args[1], ast.Constant):
                raise CalcError("the number of decimals of round must be written as a number")
            args = [self.run(a) for a in node.args]
            name = node.func.id
            if name == "percent_of":
                if len(args) != 2:
                    raise CalcError("percent_of takes two numbers: percent_of(percent, amount)")
                r = args[0] * args[1] / 100
                self.steps.append(f"{format_indian(args[0])}% of {format_indian(args[1])} = {format_indian(r)}")
                return r
            if name in ("min", "max"):
                if len(args) < 2:
                    raise CalcError(f"{name} takes two or more numbers")
                r = min(args) if name == "min" else max(args)
                self.steps.append(f"the {'smaller' if name == 'min' else 'larger'} of "
                                  f"{', '.join(format_indian(a) for a in args)} is {format_indian(r)}")
                return r
            if len(args) not in (1, 2):
                raise CalcError("round takes a number and, optionally, the number of decimals")
            places = 0
            if len(args) == 2:
                self.inputs.pop()           # the number of decimals is not an amount from the document
                if args[1] != args[1].to_integral_value() or not 0 <= args[1] <= 4:
                    raise CalcError("the number of decimals must be a whole number from 0 to 4")
                places = int(args[1])
            r = args[0].quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
            self.steps.append(f"{format_indian(args[0], 4)} rounded = {format_indian(r, places)}")
            return r
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            raise CalcError("powers are not allowed")
        if isinstance(node, ast.Name):
            raise CalcError(f"'{node.id}' is not allowed: write the number itself")
        if isinstance(node, ast.Tuple):
            raise CalcError("write numbers without commas (500000, not 5,00,000)")
        raise CalcError("only numbers, + - * /, brackets, percent_of, min, max and round are allowed")


def calculate(expression: str) -> dict:
    """Work out `expression` exactly. Returns {"expression", "value", "value_indian", "working",
    "inputs"} or {"expression", "error"} (the error is written for the model, which may call again)."""
    expr = shown = str(expression).strip()
    m = _PERCENT_OF.match(expr)
    if m:                                     # "1% of 500000" -> percent_of(1, 500000)
        expr = f"percent_of({m.group(1)}, ({m.group(2)}))"
    if not expr:
        return {"expression": shown, "error": "the expression is empty"}
    if len(expr) > MAX_CHARS:
        return {"expression": shown, "error": f"the expression is longer than {MAX_CHARS} characters"}
    if any(c in expr for c in "₹$%"):
        return {"expression": shown, "error": "write plain numbers: no ₹, Rs. or % signs "
                                             "(use percent_of(10, 48000) for 10% of 48,000)"}
    try:
        tree = ast.parse(expr.replace("×", "*").replace("÷", "/"), mode="eval")
    except SyntaxError:
        return {"expression": shown, "error": "this is not an arithmetic expression"}
    ev = _Eval()
    try:
        with localcontext() as ctx:
            ctx.prec = 28
            ctx.traps[DivisionByZero] = True
            value = ev.run(tree)
    except CalcError as e:
        return {"expression": shown, "error": str(e)}
    except (InvalidOperation, DivisionByZero, OverflowError):
        return {"expression": shown, "error": "this cannot be worked out"}
    return {"expression": shown, "value": _plain(value), "value_indian": format_indian(value),
            "working": ev.steps or [format_indian(value)],
            "inputs": [int(i) if i == i.to_integral_value() else float(i) for i in ev.inputs]}
