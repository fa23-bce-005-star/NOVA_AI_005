"""SymPy's parser uses eval(), so public input is strictly whitelisted first."""
import re
from sympy.parsing.sympy_parser import parse_expr as _parse

NAMES = {"x", "y", "z", "t", "a", "b", "n", "pi", "E", "sin", "cos", "tan", "log", "exp", "sqrt"}

def parse_expr(text):
    s = str(text).strip().replace("^", "**")
    if (not s or len(s) > 120 or not re.fullmatch(r"[A-Za-z0-9\s+\-*/().]+", s)
            or re.search(r"[A-Za-z)]\s*\.|\d{7,}|\*\*[\s(\-]*\d{3,}", s)
            or s.count("**") > 3 or re.search(r"\*\*\s*\(?\s*\w+\s*\)?\s*\*\*", s)
            or any(w not in NAMES for w in re.findall(r"[A-Za-z_]+", s))):
        raise ValueError("Unsupported expression. Use forms like 3*x**2 + sin(x).")
    return _parse(s)
