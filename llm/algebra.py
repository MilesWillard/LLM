"""Synthetic worked algebra for pretraining: problems with step-by-step solutions, made from a seed.

Every problem is built backwards from its answer (pick x = 7, then write the equation around it), so the
numbers stay small and clean. The solution comes from step rules (subtract the same thing from both sides,
divide by the coefficient, ...), not from a fixed template, and every answer is checked with exact Fraction
arithmetic before it's written. The answer is always the last number of a solution (a system ends with y,
a quadratic with its larger root), which is what rl_data.last_number reads for the reward.

Families (FAMILIES): one- and two-step equations, variables on both sides, distributing, fractions,
2x2 systems (elimination or substitution), factorable quadratics, expanding, evaluating, and word problems
(a number, ages, coins, rectangles) that turn into one of those. HELD_OUT families (consecutive integers,
travel rates) are left out of the pretraining data, so RL on them later tests transfer, not recall.

Variety, so the model learns the steps and not one layout: several wordings for every problem and step,
three step layouts, random variable names, several multiplication signs, check lines some of the time,
and sometimes 2-4 problems in one document (a worksheet).

Built into token shards like any other dataset (build(), called by scripts/data_prep/build_algebra.py
and cloud/modal_data.py --step algebra): data/datasets/algebra/tokens/<tokenizer>/{train,validation,test}/.
Validation and test are made first, from their own seeds, and train skips any problem statement that
appears in them.
"""
import math
import random
from fractions import Fraction as F

# ----------------------------------------------------------------------------------- formatting


def num(v) -> str:
    """7, -3, 7/2, -5/2."""
    v = F(v)
    return str(v.numerator) if v.denominator == 1 else f"{v.numerator}/{v.denominator}"


def paren(v) -> str:
    """A number as it appears after an operator: negatives and fractions in parentheses."""
    s = num(v)
    return f"({s})" if F(v) < 0 or F(v).denominator != 1 else s


class Style:
    """Per-document notation choices."""
    def __init__(self, rng):
        self.times = rng.choice(["·", "*", "×", "()"])      # how a substituted product is written
        self.square = rng.choice(["^2", "^2", "²"])
        self.layout = rng.choice(["numbered", "plain", "inline"])
        self.check = rng.random() < 0.7

    def mul(self, a, b) -> str:
        """a times b with numbers, for checks and evaluations: 3(7), 3·7, 3 * 7, 3 × 7."""
        if self.times == "()":
            return f"{paren(a) if F(a) < 0 else num(a)}({num(b)})"
        sep = {"·": "·", "*": " * ", "×": " × "}[self.times]
        return f"{paren(a) if F(a) < 0 else num(a)}{sep}{paren(b)}"


def term(c, var, first) -> str:
    """c*var as a term of a sum: '3x', '-x', '+ 3x', '- x', '(1/2)x'."""
    c = F(c)
    mag = abs(c)
    body = var if mag == 1 else (f"({num(mag)}){var}" if mag.denominator != 1 else f"{num(mag)}{var}")
    if first:
        return ("-" if c < 0 else "") + body
    return ("- " if c < 0 else "+ ") + body


def const(c, first) -> str:
    c = F(c)
    if first:
        return num(c)
    return ("- " if c < 0 else "+ ") + num(abs(c))


def lin(a, b, var) -> str:
    """a*var + b, written the way a person would: '3x + 4', '-x - 2', '5', '2x'."""
    a, b = F(a), F(b)
    if a == 0:
        return num(b)
    s = term(a, var, True)
    if b != 0:
        s += " " + const(b, False)
    return s


def poly2(a, b, c, var, st) -> str:
    """a*var^2 + b*var + c."""
    parts, first = [], True
    for coef, v in ((a, var + st.square), (b, var), (c, None)):
        if F(coef) == 0:
            continue
        parts.append(term(coef, v, first) if v else const(coef, first))
        first = False
    return " ".join(parts) if parts else "0"


def sub_poly2(a, b, c, x, st) -> str:
    """a*x^2 + b*x + c with the number x written in: '3(2)^2 - 5(2) + 1'."""
    parts, first = [], True
    for coef, power in ((F(a), 2), (F(b), 1), (F(c), 0)):
        if coef == 0:
            continue
        mag = abs(coef)
        sign = ("-" if coef < 0 else "") if first else ("- " if coef < 0 else "+ ")
        core = num(mag) if power == 0 else (("" if mag == 1 else num(mag)) + f"({num(x)})" + (st.square if power == 2 else ""))
        parts.append(sign + core)
        first = False
    return " ".join(parts) if parts else "0"


def factor(r, var) -> str:
    """(var - r)."""
    r = F(r)
    if r == 0:
        return var
    return f"({var} - {num(r)})" if r > 0 else f"({var} + {num(-r)})"


# -------------------------------------------------------------------------------- solution steps


class Steps:
    """Collects (reason, result) steps and writes them in the document's layout."""
    def __init__(self, st):
        self.st, self.items = st, []

    def add(self, reason, result):
        self.items.append((reason, result))

    def text(self):
        out = []
        for i, (reason, result) in enumerate(self.items, 1):
            if self.st.layout == "numbered":
                out.append(f"Step {i}: {reason}: {result}" if reason else f"Step {i}: {result}")
            elif self.st.layout == "plain":
                out.extend([reason + "." if reason else None, result])
            else:  # inline
                out.append(f"{result}    ({reason[0].lower() + reason[1:]})" if reason else result)
        return "\n".join(x for x in out if x)


def solve_linear(steps, a, b, c, d, var, rng):
    """Solve a*var + b = c*var + d by moving terms, adding each step. Returns the solution."""
    a, b, c, d = map(F, (a, b, c, d))
    assert a != c
    if c != 0:
        if c > 0:
            reason = rng.choice([f"Subtract {term(c, var, True)} from both sides", f"Take {term(c, var, True)} from both sides",
                                 f"Move {term(c, var, True)} to the left by subtracting it"])
        else:
            reason = rng.choice([f"Add {term(-c, var, True)} to both sides", f"Add {term(-c, var, True)} on both sides"])
        a, c = a - c, F(0)
        steps.add(reason, f"{lin(a, b, var)} = {num(d)}")
    if a < 0 and rng.random() < 0.5:  # sometimes flip the sides instead of dividing by a negative
        steps.add(rng.choice(["Multiply both sides by -1", "Change the sign of every term"]), f"{lin(-a, -b, var)} = {num(-d)}")
        a, b, d = -a, -b, -d
    if b != 0:
        reason = (rng.choice([f"Subtract {num(b)} from both sides", f"Take away {num(b)} on both sides"]) if b > 0
                  else rng.choice([f"Add {num(-b)} to both sides", f"Add {num(-b)} on both sides"]))
        d, b = d - b, F(0)
        steps.add(reason, f"{lin(a, 0, var)} = {num(d)}")
    if a != 1:
        x = d / a
        reason = (rng.choice([f"Divide both sides by {num(a)}", f"Divide by {num(a)}"]) if a.denominator == 1
                  else f"Multiply both sides by {num(1 / a)}")
        steps.add(reason, f"{var} = {num(x)}")
    else:
        x = d
    return x


def answer_line(rng, var, x):
    return rng.choice([f"Answer: {var} = {num(x)}", f"So {var} = {num(x)}.", f"The solution is {var} = {num(x)}.",
                       f"Answer: {num(x)}"])


def check_line(st, rng, lhs_parts, lhs_val, rhs_parts, rhs_val):
    """'Check: 3(7) + 4 = 25 ✓' with both sides worked out."""
    if rhs_parts is None:
        return rng.choice([f"Check: {lhs_parts} = {num(lhs_val)} ✓", f"Check: {lhs_parts} = {num(lhs_val)}, correct.",
                           f"Check: substituting gives {lhs_parts} = {num(lhs_val)}, which matches."])
    assert lhs_val == rhs_val, (lhs_val, rhs_val)
    return (f"Check: left side {lhs_parts} = {num(lhs_val)}, right side {rhs_parts} = {num(rhs_val)}. "
            + rng.choice(["✓", "They match.", "Both sides agree."]))


def sub_lin(st, a, b, x):
    """a*x + b with x substituted, as text: '3(7) + 4'."""
    a, b = F(a), F(b)
    s = st.mul(a, x) if a not in (1, -1) else (("-" if a < 0 else "") + paren(x))
    if b != 0:
        s += " " + const(b, False)
    return s


VARS = ["x", "x", "x", "y", "n", "a", "t", "m", "k", "z"]
NAMES = ["Ana", "Ben", "Chloe", "Dev", "Elena", "Femi", "Grace", "Hiro", "Ivan", "Jada", "Kofi", "Lena",
         "Marco", "Nadia", "Omar", "Priya", "Quinn", "Rosa", "Sam", "Tariq", "Uma", "Victor", "Wen", "Yusuf"]


def nonzero(rng, lo, hi):
    while True:
        v = rng.randint(lo, hi)
        if v != 0:
            return v


def pick_answer(rng, lo=-12, hi=12):
    return F(rng.randint(lo, hi))


# ----------------------------------------------------------------------------------- families
# Each returns (problem text, solution text, answer).


def one_step(rng, st):
    v, x = rng.choice(VARS), pick_answer(rng, -20, 20)
    kind = rng.choice(["add", "sub", "mul", "div"])
    steps = Steps(st)
    if kind in ("add", "sub"):
        b = nonzero(rng, 1, 30) * (1 if kind == "add" else -1)
        eq = f"{lin(1, b, v)} = {num(x + b)}"
        x2 = solve_linear(steps, 1, b, 0, x + b, v, rng)
        chk = (sub_lin(st, 1, b, x), x + b)
    elif kind == "mul":
        a = nonzero(rng, -12, 12)
        a = a if a != 1 else 2
        eq = f"{lin(a, 0, v)} = {num(a * x)}"
        x2 = solve_linear(steps, a, 0, 0, a * x, v, rng)
        chk = (sub_lin(st, a, 0, x), a * x)
    else:
        a = rng.randint(2, 9)
        x = F(a * rng.randint(-10, 10))
        eq = f"{v}/{a} = {num(x / a)}"
        steps.add(f"Multiply both sides by {a}", f"{v} = {num(x)}")
        x2 = x
        chk = (f"{paren(x)}/{a}", x / a)
    assert x2 == x
    prompt = rng.choice([f"Solve for {v}: {eq}", f"Solve {eq}.", f"Find {v} if {eq}.", f"What is {v} if {eq}?"])
    tail = [check_line(st, rng, chk[0], chk[1], None, None)] if st.check else []
    return prompt, steps.text(), tail, answer_line(rng, v, x), x


def two_step(rng, st):
    v, x = rng.choice(VARS), pick_answer(rng)
    a = nonzero(rng, -12, 12)
    a = a if a not in (1, -1) else rng.choice([2, 3, -2, 5])
    b = nonzero(rng, -30, 30)
    c = a * x + b
    steps = Steps(st)
    assert solve_linear(steps, a, b, 0, c, v, rng) == x
    eq = f"{lin(a, b, v)} = {num(c)}"
    prompt = rng.choice([f"Solve for {v}: {eq}", f"Solve {eq}.", f"Find the value of {v}: {eq}"])
    tail = [check_line(st, rng, sub_lin(st, a, b, x), c, None, None)] if st.check else []
    return prompt, steps.text(), tail, answer_line(rng, v, x), x


def both_sides(rng, st):
    v, x = rng.choice(VARS), pick_answer(rng)
    while True:
        a, c = nonzero(rng, -10, 10), nonzero(rng, -10, 10)
        if a != c:
            break
    b = rng.randint(-25, 25)
    d = (a - c) * x + b
    if rng.random() < 0.2:  # a fraction answer now and then
        x = F(rng.randint(-20, 20), a - c) if abs(a - c) > 1 else x
        d = (a - c) * x + b
    steps = Steps(st)
    assert solve_linear(steps, a, b, c, d, v, rng) == x
    eq = f"{lin(a, b, v)} = {lin(c, d, v)}"
    prompt = rng.choice([f"Solve for {v}: {eq}", f"Solve {eq}.", f"Find {v}: {eq}"])
    tail = ([check_line(st, rng, sub_lin(st, a, b, x), a * x + b, sub_lin(st, c, d, x), c * x + d)]
            if st.check else [])
    return prompt, steps.text(), tail, answer_line(rng, v, x), x


def distribute(rng, st):
    v, x = rng.choice(VARS), pick_answer(rng)
    p = nonzero(rng, -9, 9)
    p = p if p != 1 else 3
    q = nonzero(rng, -12, 12)
    s = rng.randint(-20, 20)
    steps = Steps(st)
    if rng.random() < 0.6:   # p(v + q) + s = rhs
        rhs = p * (x + q) + s
        eq = f"{num(p) if p != -1 else '-'}{factor(-q, v)} {const(s, False)} = {num(rhs)}" if s else \
             f"{num(p) if p != -1 else '-'}{factor(-q, v)} = {num(rhs)}"
        steps.add(rng.choice([f"Distribute the {num(p)}", f"Expand the brackets", f"Multiply out {num(p)}{factor(-q, v)}"]),
                  f"{lin(p, p * q, v)} {const(s, False)} = {num(rhs)}" if s else f"{lin(p, p * q, v)} = {num(rhs)}")
        if s:
            steps.add("Combine the constants", f"{lin(p, p * q + s, v)} = {num(rhs)}")
        assert solve_linear(steps, p, p * q + s, 0, rhs, v, rng) == x
        lhs_txt = f"{st.mul(p, x + q)} {const(s, False)}" if s else st.mul(p, x + q)
        tail = [check_line(st, rng, lhs_txt, rhs, None, None)] if st.check else []
    else:                    # p(v + q) = r(v + w), with p != r
        while True:
            r = nonzero(rng, -9, 9)
            if r != p:
                break
        w = rng.randint(-10, 10)
        # choose x, then fix w so both sides agree: p(x+q) = r(x+w)  ->  w = (p(x+q) - r x) / r
        w = F(p * (x + q) - r * x, r)
        if w.denominator != 1:
            return two_step(rng, st)
        eq = f"{num(p) if p != -1 else '-'}{factor(-q, v)} = {num(r) if r != -1 else '-'}{factor(-w, v)}"
        steps.add("Distribute on both sides", f"{lin(p, p * q, v)} = {lin(r, r * w, v)}")
        assert solve_linear(steps, p, p * q, r, r * w, v, rng) == x
        tail = ([check_line(st, rng, st.mul(p, x + q), p * (x + q), st.mul(r, x + w), r * (x + w))]
                if st.check else [])
    prompt = rng.choice([f"Solve for {v}: {eq}", f"Solve {eq}.", f"Find {v} when {eq}."])
    return prompt, steps.text(), tail, answer_line(rng, v, x), x


def fractions(rng, st):
    v = rng.choice(VARS)
    a = rng.randint(2, 9)
    b = nonzero(rng, -15, 15)
    steps = Steps(st)
    if rng.random() < 0.5:   # (v + b)/a = c
        c = rng.randint(-10, 10)
        x = F(a * c - b)
        eq = f"({lin(1, b, v)})/{a} = {num(c)}"
        steps.add(f"Multiply both sides by {a}", f"{lin(1, b, v)} = {num(a * c)}")
        assert solve_linear(steps, 1, b, 0, a * c, v, rng) == x
        chk = (f"({sub_lin(st, 1, b, x)})/{a}", F(x + b, a))
    else:                    # v/a + b = c
        x = F(a * rng.randint(-10, 10))
        c = x / a + b
        eq = f"{v}/{a} {const(b, False)} = {num(c)}"
        steps.add((f"Subtract {num(b)} from both sides" if b > 0 else f"Add {num(-b)} to both sides"),
                  f"{v}/{a} = {num(c - b)}")
        steps.add(f"Multiply both sides by {a}", f"{v} = {num(x)}")
        chk = (f"{paren(x)}/{a} {const(b, False)}", c)
    prompt = rng.choice([f"Solve for {v}: {eq}", f"Solve {eq}.", f"Find {v}: {eq}"])
    tail = [check_line(st, rng, chk[0], chk[1], None, None)] if st.check else []
    return prompt, steps.text(), tail, answer_line(rng, v, x), x


def eq2(a, b, c, u, w):
    return f"{lin(a, 0, u)} {term(b, w, False)} = {num(c)}"


def system(rng, st):
    u, w = rng.choice([("x", "y"), ("x", "y"), ("a", "b"), ("m", "n"), ("p", "q")])
    x0, y0 = F(rng.randint(-9, 9)), F(rng.randint(-9, 9))
    while True:
        a1, b1, a2, b2 = (nonzero(rng, -7, 7) for _ in range(4))
        if a1 * b2 - a2 * b1 != 0:
            break
    if rng.random() < 0.35:
        a1 = 1  # substitution is natural when one coefficient is 1
    if a1 * b2 - a2 * b1 == 0:
        return two_step(rng, st)
    c1, c2 = a1 * x0 + b1 * y0, a2 * x0 + b2 * y0
    e1, e2 = eq2(a1, b1, c1, u, w), eq2(a2, b2, c2, u, w)
    steps = Steps(st)
    if a1 == 1:
        steps.add(f"Solve the first equation for {u}", f"{u} = {lin(-b1, c1, w)}")
        steps.add(f"Substitute into the second equation",
                  f"{num(a2) if a2 not in (1, -1) else ('-' if a2 < 0 else '')}({lin(-b1, c1, w)}) {term(b2, w, False)} = {num(c2)}")
        steps.add("Distribute", f"{lin(-a2 * b1, a2 * c1, w)} {term(b2, w, False)} = {num(c2)}")
        k, rhs0 = b2 - a2 * b1, a2 * c1
        steps.add("Combine like terms", f"{lin(k, rhs0, w)} = {num(c2)}")
        y = solve_linear(steps, k, rhs0, 0, c2, w, rng)
        steps.add(f"Substitute {w} = {num(y)} back", f"{u} = {sub_lin(st, -b1, c1, y)} = {num(-b1 * y + c1)}")
        x = -b1 * y + c1
    else:
        g = math.gcd(abs(a1), abs(a2))
        k1, k2 = F(a2, g), F(a1, g)
        n1 = (a1 * k1, b1 * k1, c1 * k1)
        n2 = (a2 * k2, b2 * k2, c2 * k2)
        if k1 != 1:
            steps.add(f"Multiply the first equation by {num(k1)}", eq2(*n1, u, w))
        if k2 != 1:
            steps.add(f"Multiply the second equation by {num(k2)}", eq2(*n2, u, w))
        k, rhs = n1[1] - n2[1], n1[2] - n2[2]
        steps.add(f"Subtract the second equation from the first to eliminate {u}", f"{lin(k, 0, w)} = {num(rhs)}")
        y = solve_linear(steps, k, 0, 0, rhs, w, rng)
        steps.add(f"Substitute {w} = {num(y)} into the first equation", f"{lin(a1, b1 * y, u)} = {num(c1)}")
        x = solve_linear(steps, a1, b1 * y, 0, c1, u, rng)
    assert (x, y) == (x0, y0)
    prompt = rng.choice([f"Solve the system:\n{e1}\n{e2}", f"Solve the system of equations\n{e1}\n{e2}",
                         f"Find {u} and {w} if\n{e1}\n{e2}"])
    tail = ([f"Check: {sub_lin(st, a1, 0, x)} {const(b1 * y, False)} = {num(c1)} and "
             f"{sub_lin(st, a2, 0, x)} {const(b2 * y, False)} = {num(c2)} ✓"] if st.check else [])
    final = rng.choice([f"Answer: {u} = {num(x)}, {w} = {num(y)}", f"So {u} = {num(x)} and {w} = {num(y)}.",
                        f"The solution is ({num(x)}, {num(y)})."])
    return prompt, steps.text(), tail, final, y


def quadratic(rng, st):
    v = rng.choice(["x", "x", "x", "t", "n", "z"])
    r1, r2 = sorted((F(rng.randint(-10, 10)), F(rng.randint(-10, 10))))
    k = rng.choice([1, 1, 1, 1, 2, 3, -1])
    p, q = -(r1 + r2), r1 * r2
    steps = Steps(st)
    eq = f"{poly2(k, k * p, k * q, v, st)} = 0"
    if k != 1:
        steps.add(f"Divide both sides by {num(k)}", f"{poly2(1, p, q, v, st)} = 0")
    if q == 0:
        other = r1 if r2 == 0 else r2
        steps.add(f"Factor out {v}", f"{v}{factor(other, v)} = 0" if other != 0 else f"{v}{st.square} = 0")
    else:
        steps.add(rng.choice([f"Find two numbers that multiply to {num(q)} and add to {num(p)}: {num(-r1)} and {num(-r2)}",
                              f"We need two numbers with product {num(q)} and sum {num(p)}: {num(-r1)} and {num(-r2)}"]),
                  f"{factor(r1, v)}{factor(r2, v)} = 0")
    if r1 == r2:
        steps.add("Both factors are the same, so there is one root", f"{v} = {num(r1)}")
        final = rng.choice([f"Answer: {v} = {num(r1)} (a double root)", f"So {v} = {num(r1)}."])
    else:
        steps.add("Set each factor equal to zero", f"{v} = {num(r1)} or {v} = {num(r2)}")
        final = rng.choice([f"Answer: {v} = {num(r1)} or {v} = {num(r2)}", f"The solutions are {num(r1)} and {num(r2)}.",
                            f"So {v} = {num(r1)} or {v} = {num(r2)}."])
    for r in (r1, r2):
        assert k * r * r + k * p * r + k * q == 0
    prompt = rng.choice([f"Solve {eq}.", f"Solve for {v}: {eq}", f"Find the roots of {eq}."])
    tail = [f"Check {v} = {num(r2)}: {sub_poly2(1, p, q, r2, st)} = 0 ✓"] if st.check and r1 != r2 else []
    return prompt, steps.text(), tail, final, r2


def expand(rng, st):
    v = rng.choice(["x", "x", "y", "a", "n"])
    a, b = nonzero(rng, -9, 9), nonzero(rng, -9, 9)
    steps = Steps(st)
    expr = f"{factor(-a, v)}{factor(-b, v)}"
    steps.add("Multiply each term of the first bracket by each term of the second",
              f"{v}{st.square} {term(b, v, False)} {term(a, v, False)} {const(a * b, False)}")
    steps.add("Combine like terms", poly2(1, a + b, a * b, v, st))
    prompt = rng.choice([f"Expand {expr}.", f"Expand and simplify {expr}.", f"Multiply out {expr}."])
    final = f"Answer: {poly2(1, a + b, a * b, v, st)}"
    return prompt, steps.text(), [], final, F(a * b)


def evaluate(rng, st):
    v = rng.choice(["x", "x", "a", "t", "n"])
    a, b, c = nonzero(rng, -5, 5), rng.randint(-9, 9), rng.randint(-15, 15)
    x = F(rng.randint(-6, 6))
    expr = poly2(a, b, c, v, st)
    steps = Steps(st)
    steps.add(f"Substitute {v} = {num(x)}", sub_poly2(a, b, c, x, st))
    sq = x * x
    pieces = [num(a * sq)] + ([const(b * x, False)] if b else []) + ([const(c, False)] if c else [])
    steps.add(f"Square first: {paren(x)}{st.square} = {num(sq)}, then multiply", " ".join(pieces))
    val = a * sq + b * x + c
    steps.add("Add up", num(val))
    prompt = rng.choice([f"Evaluate {expr} when {v} = {num(x)}.", f"Find the value of {expr} for {v} = {num(x)}.",
                         f"If {v} = {num(x)}, what is {expr}?"])
    return prompt, steps.text(), [], rng.choice([f"Answer: {num(val)}", f"The value is {num(val)}."]), val


# ---- word problems: set up an equation in words, then solve it with the same steps


def number_puzzle(rng, st):
    x = pick_answer(rng, -15, 30)
    a = rng.randint(2, 9)
    b = nonzero(rng, -20, 20)
    word_a = {2: "Twice", 3: "Three times", 4: "Four times", 5: "Five times"}.get(a, f"{a} times")
    change = f"increased by {b}" if b > 0 else f"decreased by {-b}"
    then = f"{b} is added" if b > 0 else f"{-b} is subtracted"
    prompt = rng.choice([f"{word_a} a number, {change}, is {num(a * x + b)}. What is the number?",
                         f"A number is multiplied by {a}, then {then}. The result is {num(a * x + b)}. Find the number."])
    steps = Steps(st)
    steps.add("Let n be the number. Write the equation", f"{lin(a, b, 'n')} = {num(a * x + b)}")
    assert solve_linear(steps, a, b, 0, a * x + b, "n", rng) == x
    return prompt, steps.text(), [], rng.choice([f"The number is {num(x)}.", f"Answer: {num(x)}"]), x


def ages(rng, st):
    p1, p2 = rng.sample(NAMES, 2)
    young = F(rng.randint(3, 40))
    diff = rng.randint(1, 30)
    total = 2 * young + diff
    prompt = rng.choice([f"{p1} is {diff} years older than {p2}. Their ages add up to {num(total)}. How old is {p2}?",
                         f"The sum of {p1}'s and {p2}'s ages is {num(total)}, and {p1} is {diff} years older. How old is {p2}?"])
    steps = Steps(st)
    steps.add(f"Let a be {p2}'s age, so {p1} is a + {diff}. Their ages add up to {num(total)}",
              f"a + (a + {diff}) = {num(total)}")
    steps.add("Combine like terms", f"2a + {diff} = {num(total)}")
    assert solve_linear(steps, 2, diff, 0, total, "a", rng) == young
    final = rng.choice([f"{p2} is {num(young)} years old.", f"Answer: {num(young)}"])
    return prompt, steps.text(), [f"Check: {num(young)} + {num(young + diff)} = {num(total)} ✓"] if st.check else [], final, young


def coins(rng, st):
    small, big, sname, bname = rng.choice([(5, 10, "nickels", "dimes"), (10, 25, "dimes", "quarters"),
                                           (5, 25, "nickels", "quarters"), (1, 5, "pennies", "nickels")])
    total_n = rng.randint(8, 60)
    nb = F(rng.randint(1, total_n - 1))
    value = int(small * (total_n - nb) + big * nb)
    dollars = f"${value // 100}.{value % 100:02d}" if value >= 100 else f"{value} cents"
    prompt = (f"A jar holds only {sname} and {bname}: {total_n} coins worth {dollars} in total. "
              f"How many {bname} are there?")
    steps = Steps(st)
    steps.add(f"Let d be the number of {bname}, so there are {total_n} - d {sname}. In cents",
              f"{small}({total_n} - d) + {big}d = {num(value)}")
    steps.add("Distribute", f"{small * total_n} - {small}d + {big}d = {num(value)}")
    steps.add("Combine like terms", f"{lin(big - small, small * total_n, 'd')} = {num(value)}")
    assert solve_linear(steps, big - small, small * total_n, 0, value, "d", rng) == nb
    return prompt, steps.text(), [], rng.choice([f"There are {num(nb)} {bname}.", f"Answer: {num(nb)}"]), nb


def rectangle(rng, st):
    w = F(rng.randint(2, 30))
    k = rng.choice([1, 2, 3])
    d = rng.randint(1, 15)
    length = k * w + d
    perim = 2 * (w + length)
    unit = rng.choice(["m", "cm", "ft", "in"])
    more = f"{d} {unit} more than {'twice ' if k == 2 else 'three times ' if k == 3 else ''}its width"
    prompt = f"A rectangle's length is {more}. Its perimeter is {num(perim)} {unit}. Find the width."
    steps = Steps(st)
    steps.add(f"Let w be the width, so the length is {lin(k, d, 'w')}. Perimeter = 2(width + length)",
              f"2(w + {lin(k, d, 'w')}) = {num(perim)}")
    steps.add("Combine inside the brackets", f"2({lin(k + 1, d, 'w')}) = {num(perim)}")
    steps.add("Distribute", f"{lin(2 * (k + 1), 2 * d, 'w')} = {num(perim)}")
    assert solve_linear(steps, 2 * (k + 1), 2 * d, 0, perim, "w", rng) == w
    return prompt, steps.text(), [], rng.choice([f"The width is {num(w)} {unit}.", f"Answer: {num(w)} {unit}"]), w


# held out of pretraining (see HELD_OUT)

def consecutive(rng, st):
    n0 = F(rng.randint(-20, 60))
    count = rng.choice([2, 3, 4])
    total = count * n0 + count * (count - 1) // 2
    prompt = f"The sum of {count} consecutive integers is {num(total)}. What is the largest of them?"
    steps = Steps(st)
    terms = " + ".join(["n"] + [f"(n + {i})" for i in range(1, count)])
    steps.add("Let n be the smallest integer", f"{terms} = {num(total)}")
    steps.add("Combine like terms", f"{lin(count, count * (count - 1) // 2, 'n')} = {num(total)}")
    assert solve_linear(steps, count, count * (count - 1) // 2, 0, total, "n", rng) == n0
    largest = n0 + count - 1
    steps.add("The largest is n + " + str(count - 1), num(largest))
    return prompt, steps.text(), [], f"Answer: {num(largest)}", largest


def travel(rng, st):
    s1, s2 = rng.randint(20, 90), rng.randint(20, 90)
    t = F(rng.randint(1, 8))
    dist = (s1 + s2) * t
    prompt = (f"Two cars leave the same place at the same time and drive in opposite directions, one at {s1} km/h "
              f"and the other at {s2} km/h. After how many hours are they {num(dist)} km apart?")
    steps = Steps(st)
    steps.add("Let t be the time in hours. The distance between them grows by both speeds",
              f"{s1}t + {s2}t = {num(dist)}")
    steps.add("Combine like terms", f"{s1 + s2}t = {num(dist)}")
    assert solve_linear(steps, s1 + s2, 0, 0, dist, "t", rng) == t
    return prompt, steps.text(), [], f"Answer: {num(t)} hours", t


FAMILIES = {  # name -> (generator, weight)
    "one_step": (one_step, 1.0), "two_step": (two_step, 2.0), "both_sides": (both_sides, 2.0),
    "distribute": (distribute, 2.0), "fractions": (fractions, 1.5), "system": (system, 2.0),
    "quadratic": (quadratic, 2.0), "expand": (expand, 0.7), "evaluate": (evaluate, 1.0),
    "number_puzzle": (number_puzzle, 1.0), "ages": (ages, 0.8), "coins": (coins, 0.8), "rectangle": (rectangle, 0.8),
}
HELD_OUT = {"consecutive": (consecutive, 1.0), "travel": (travel, 1.0)}

PROBLEM_HEAD = ["Problem: ", "Question: ", "", "Exercise: ", "Q: "]
SOLUTION_HEAD = ["Solution:", "Solution:", "Step-by-step solution:", "Let's solve it step by step.", "A:", "Working:"]


def problem(rng, families=FAMILIES):
    """One (statement, worked solution) pair, as text."""
    names = list(families)
    name = rng.choices(names, weights=[families[n][1] for n in names])[0]
    st = Style(rng)
    stmt, steps, tail, final, _ = families[name][0](rng, st)
    return name, stmt, steps, tail, final


def document(rng, families=FAMILIES):
    """A document: usually one problem, sometimes a short worksheet. Returns (text, problem statements)."""
    k = 1 if rng.random() < 0.8 else rng.randint(2, 4)
    head, sol = rng.choice(PROBLEM_HEAD), rng.choice(SOLUTION_HEAD)
    parts, stmts = [], []
    for i in range(k):
        _, stmt, steps, tail, final = problem(rng, families)
        stmts.append(stmt)
        h = f"{i + 1}. " if k > 1 else head
        parts.append("\n".join([f"{h}{stmt}", "", sol, steps, *tail, final]))
    return "\n\n".join(parts), stmts


# ------------------------------------------------------------------------------------- building

SPLIT_SEEDS = {"validation": 1001, "test": 2002, "train": 3003}  # RL later uses other seeds


def build(tokens_root, tokenizer, tok_hash, train_tokens=220_000_000, eval_tokens=1_000_000, log=print):
    """Write algebra token shards for train, validation and test. Validation/test first; train skips
    their problem statements."""
    from llm.shards import tokenize_rows, source_name
    seen = set()

    def rows(split, n_tokens):
        rng = random.Random(SPLIT_SEEDS[split])
        made, est = 0, 0
        while est < n_tokens:
            text, stmts = document(rng)
            if split == "train" and any(s in seen for s in stmts):
                continue
            if split != "train":
                seen.update(stmts)
            made += 1
            est += len(text) / 2.5  # ~2.5 characters per GPT-2 token on this text; the real count is in done/
            yield {"text": text}

    counts = {}
    for split, n in (("validation", eval_tokens), ("test", eval_tokens), ("train", train_tokens)):
        c = tokenize_rows(rows(split, n), lambda r, s=split: s, "text", tokenizer, tokens_root, "algebra",
                          source_name(split, "g00000"), tok_hash, log=log)
        counts.update(c)
        log(f"algebra {split}: {c[split]['docs']:,} documents, {c[split]['tokens']:,} tokens")
    return counts


# --------------------------------------------------------------------------------- evaluation

EVAL_SEED = 4004
NO_EVAL = {"expand"}  # its answer is an expression, not one number


def eval_problems(n, held_out=False, seed=EVAL_SEED):
    """n (statement, answer) pairs for a few-shot accuracy check, from their own seed. Train-family problems
    come from FAMILIES (minus NO_EVAL); held_out=True draws from HELD_OUT instead."""
    fams = HELD_OUT if held_out else {k: v for k, v in FAMILIES.items() if k not in NO_EVAL}
    rng = random.Random(seed + (1 if held_out else 0))
    names = list(fams)
    out = []
    for _ in range(n):
        name = rng.choices(names, weights=[fams[k][1] for k in names])[0]
        stmt, _, _, _, answer = fams[name][0](rng, Style(rng))
        out.append((name, stmt, answer))
    return out


def few_shot_prefix(k=2, seed=EVAL_SEED + 7):
    """k worked examples in one fixed format, for prompting a base model."""
    rng = random.Random(seed)
    parts = []
    for _ in range(k):
        st = Style(rng)
        st.layout, st.check = "numbered", False
        stmt, steps, _, final, _ = two_step(rng, st) if not parts else both_sides(rng, st)
        parts.append(f"Problem: {stmt}\n\nSolution:\n{steps}\n{final}")
    return "\n\n".join(parts) + "\n\n"


NUMBER = __import__("re").compile(r"-?\d+(?:/\d+)?")


def last_answer(text):
    """The last number (integer or a/b) in text, as a Fraction, or None."""
    found = NUMBER.findall(text)
    if not found:
        return None
    try:
        return F(found[-1])
    except (ValueError, ZeroDivisionError):
        return None
