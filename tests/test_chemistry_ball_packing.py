"""Tests of tools/chemistry/ball_packing.py (the checker of ball-packing-average-coordination-above-12-6129).

    python3 -I tests/test_chemistry_ball_packing.py            about 20 s with numpy (the last tests read the 25,599-ball
                                                                answer of evidence/, if it is there); Python 3.10+

Known packings whose numbers of touching pairs are classical (the 16-cell: 8 balls, 24 pairs; the 600-cell: 120
balls, 720 pairs), the same against a moved record (the accepting path), wrong objects off by one number, pairs
that miss or overlap by 2^-13 to 2^-101 (decided by the exact routine), reducible and non-monic polynomials,
a rational alpha, roots at the ends of the interval, intervals with no root or two roots, balls with negative
fifth coordinate, other generators of the same field, malformed and oversized files, and the limits of the record.
Every refusal is also checked for its kind ("refusal": limit, format, geometry or value). Then parts of the checker
in a fresh interpreter: the set-up of the limits under limits inherited from a runner, the bound of precision(), and
the handling of a memory error. Tests that only Linux can run (the address-space limit) print "skip" elsewhere.
"""
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile

try:
    import resource
except ImportError:                      # not on this platform: the tests of the limit set-up are skipped
    resource = None

ROOT = os.path.realpath(os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
CHECKER = os.path.join(ROOT, "tools", "chemistry", "ball_packing.py")
PID = "ball-packing-average-coordination-above-12-6129"
RECORD = os.path.join(ROOT, "tools", "chemistry", "records", PID + ".json")
ANSWER = os.path.join(ROOT, "evidence", "chemistry", PID, "devon7y-1", "answer.txt")
TMP = tempfile.mkdtemp(prefix="ball-packing-test-")
FAILED = []
COUNT = [0]
LINUX = sys.platform.startswith("linux")      # where the address-space limit can be set (the checker is strict there)

try:
    import numpy  # noqa: F401
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False

# A fresh interpreter with the checker imported as `bp` (its main() runs only when the code calls it); -B keeps
# __pycache__ out of tools/.
CHILD = ("import importlib.util, json, resource, sys\n"
         "spec = importlib.util.spec_from_file_location('ball_packing', %r)\n"
         "bp = importlib.util.module_from_spec(spec)\n"
         "spec.loader.exec_module(bp)\n") % CHECKER
MAIN = "\nsys.argv = sys.argv[1:]\nbp.main()\n"


def record(**changes):
    with open(RECORD, encoding="utf-8") as f:
        rec = json.load(f)
    limits = changes.pop("limits", {})
    rec.update(changes)
    rec["limits"] = dict(rec["limits"], **limits)
    path = os.path.join(TMP, "record-%d.json" % COUNT[0])
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rec, f)
    return path


def run(text, rec=None, path=None, inherit=None, via=None):
    """The verdict as a dict, with "_exit" and "_lines". inherit: a function run in the child before the checker
    starts (limits set by a runner). via: code run in a fresh interpreter with the checker imported as bp, before
    bp.main() is called there with the same arguments; the last line it writes to standard error is "_side"."""
    if path is None:
        path = os.path.join(TMP, "answer-%d.txt" % COUNT[0])
        with open(path, "wb") as f:
            f.write(text if isinstance(text, bytes) else text.encode("ascii"))
    if via is None:
        cmd = [sys.executable, "-I", CHECKER, rec or RECORD, path]
    else:
        cmd = [sys.executable, "-I", "-B", "-c", CHILD + via + MAIN, CHECKER, rec or RECORD, path]
    p = subprocess.run(cmd, capture_output=True, timeout=900, preexec_fn=inherit)
    lines = p.stdout.decode("ascii", "replace").strip().split("\n")
    try:
        v = json.loads(lines[-1])
    except ValueError:
        v = {"verdict": "NO JSON", "reason": p.stdout[-200:].decode("ascii", "replace") + p.stderr[-300:].decode("ascii", "replace")}
    v["_exit"] = p.returncode
    v["_lines"] = len(lines)
    if via is not None:
        err = p.stderr.decode("ascii", "replace").strip().split("\n")
        try:
            v["_side"] = json.loads(err[-1])
        except ValueError:
            v["_side"] = err[-1][-300:]
    return v


def expect(name, text, verdict="refused", reason="", rec=None, path=None, refusal=None, inherit=None, via=None,
           side=None, **fields):
    """A refused verdict must name its kind (refusal=...); accepted and error verdicts must have no "refusal".
    side: a test of what the `via` code reported. A `via` code that prints {"skip": why} and stops skips the check
    (with a visible "skip"), as in unit()."""
    COUNT[0] += 1
    v = run(text, rec, path, inherit, via)
    if "skip" in v:
        COUNT[0] -= 1                            # not counted
        print("skip  %s (%s)" % (name, v["skip"]))
        return
    code = {"accepted": 0, "refused": 1, "error": 2}.get(verdict)
    ok = v.get("verdict") == verdict and v["_exit"] == code and v["_lines"] == 1 and reason in v.get("reason", "")
    ok = ok and (refusal is not None) == (verdict == "refused") and v.get("refusal") == refusal
    for k, want in fields.items():
        ok = ok and v.get(k) == want
    if side is not None:
        ok = ok and side(v.get("_side"))
    print("%s  %s" % ("ok  " if ok else "FAIL", name))
    if not ok:
        FAILED.append(name)
        print("      wanted %s %r %s %s; got %s" % (verdict, reason, refusal, fields,
                                                    {k: x for k, x in v.items() if k != "file_sha256"}))


def unit(name, code, want):
    """A part of the checker in a fresh interpreter: code prints one line of JSON, which must equal want; a line
    {"skip": why} skips the check (with a visible "skip")."""
    p = subprocess.run([sys.executable, "-I", "-B", "-c", CHILD + code], capture_output=True, timeout=900)
    out = p.stdout.decode("ascii", "replace").strip().split("\n")
    try:
        got = json.loads(out[-1])
    except ValueError:
        got = {"NO JSON": p.stderr[-400:].decode("ascii", "replace")}
    if isinstance(got, dict) and "skip" in got:
        print("skip  %s (%s)" % (name, got["skip"]))
        return
    COUNT[0] += 1
    ok = p.returncode == 0 and got == want
    print("%s  %s" % ("ok  " if ok else "FAIL", name))
    if not ok:
        FAILED.append(name)
        print("      wanted %s; got %s (exit %d)" % (want, got, p.returncode))


def packing(poly, interval, balls):
    return "\n".join(["poly " + poly, "interval " + interval, "n %d" % len(balls)] + balls) + "\n"


# --- the 16-cell: balls of angular radius pi/4 around +-e_i; alpha = sqrt 2; v = (+-alpha e_i, 1) -------------------
def minus(coordinate):
    """The coordinate -x, term by term."""
    return ",".join("0" if t == "0" else t[1:] if t.startswith("-") else "-" + t for t in coordinate.split(","))


def cross(alpha="0,1", one="1"):
    out = []
    for i in range(4):
        for a in (alpha, minus(alpha)):
            c = ["0"] * 4
            c[i] = a
            out.append(" ".join(c + [one]))
    return out


C16 = cross()
expect("16-cell, alpha = sqrt 2: 8 balls, 24 touching pairs", packing("-2 0 1", "1 2", C16),
       reason="no improvement", refusal="value", balls=8, contacts=24, value=2 * 24 * 607 - 8 * 7656, average="6/1")
expect("16-cell against the record 5: accepted", packing("-2 0 1", "1 2", C16), "accepted",
       rec=record(record_numerator=5, record_denominator=1), balls=8, contacts=24, value=8)
expect("16-cell against the record 6: a tie is refused", packing("-2 0 1", "1 2", C16), reason="no improvement",
       refusal="value", rec=record(record_numerator=6, record_denominator=1), value=0)
expect("16-cell against the record 47/8", packing("-2 0 1", "1 2", C16), "accepted",
       rec=record(record_numerator=47, record_denominator=8), value=2 * 24 * 8 - 8 * 47)
expect("16-cell with CRLF line ends, comments and blank lines",
       packing("-2 0 1", "1 2", C16).replace("\n", "\r\n# a comment\r\n\r\n"), reason="no improvement", refusal="value",
       contacts=24)
expect("16-cell, the same numbers as fractions not in lowest terms",
       packing("-2 0 1", "2/2 4/2", [b.replace("0,1", "0/5,3/3").replace("0,-1", "0,-7/7") for b in C16]),
       reason="no improvement", refusal="value", contacts=24)
expect("16-cell, non-monic polynomial 6x^2 - 12", packing("-12 0 6", "1 2", C16), reason="no improvement",
       refusal="value", contacts=24)
expect("16-cell, polynomial with a negative leading coefficient", packing("2 0 -1", "1 2", C16),
       reason="no improvement", refusal="value", contacts=24)
expect("16-cell, alpha = -sqrt 2 in [-2,-1]", packing("-2 0 1", "-2 -1", C16), reason="no improvement",
       refusal="value", contacts=24)
expect("16-cell, polynomial (x^2-2)^2 (not squarefree)", packing("4 0 -4 0 1", "1 2", C16),
       reason="no improvement", refusal="value", contacts=24)
expect("16-cell, reducible polynomial (x^2-2)(x^2-3)", packing("6 0 -5 0 1", "1 3/2", C16),
       reason="no improvement", refusal="value", contacts=24)
# the number 1 written as 1 + (alpha^2 - 2), and sqrt 2 as alpha + (alpha^3 - 2 alpha): nonzero polynomials that
# vanish at alpha, so the zero tests need the gcd with the polynomial
HID = cross(alpha="0,-1,0,1", one="-1,0,1")
expect("16-cell over (x^2-2)(x^2-3), coordinates not reduced", packing("6 0 -5 0 1", "1 3/2", HID),
       reason="no improvement", refusal="value", balls=8, contacts=24)
expect("the same file with the interval around sqrt 3: not unit vectors", packing("6 0 -5 0 1", "3/2 2", HID),
       reason="<v,v> is not 1", refusal="geometry", step=2, ball=0)
expect("16-cell, alpha = sqrt 2 as a root of (x^2-2)(x-7) with [1,7]: two roots", packing("14 -2 -7 1", "1 7", C16),
       reason="contains 2 real roots", refusal="geometry", step=1)
expect("interval without a root", packing("-2 0 1", "3/2 2", C16), reason="contains 0 real roots", refusal="geometry",
       step=1)
expect("interval with both roots", packing("-2 0 1", "-2 2", C16), reason="contains 2 real roots", refusal="geometry",
       step=1)
expect("polynomial without real roots", packing("1 0 1", "-2 2", C16), reason="contains 0 real roots",
       refusal="geometry", step=1)
# a rational alpha: alpha = 1; balls (+-(alpha + 1/3) e_i... are not unit; use v = (+-x e_i, t) with x = 5/3, t = 4/3
RAT = [" ".join(c) for c in ([s + "5/3" if j == i else "0" for j in range(4)] + ["4/3"]
                             for i in range(4) for s in ("", "-"))]
expect("rational coordinates only (alpha = 1 is not used): 8 balls with <v,w> = -16/9",
       packing("-1 1", "0 2", RAT), reason="no improvement", refusal="value", balls=8, contacts=0)
RATA = cross(alpha="0,5/3", one="1/3,1")           # 5/3 = (5/3) alpha and 4/3 = 1/3 + alpha when alpha = 1
expect("the same balls written with alpha = 1, the upper end of the interval, in (x-1)(x-5)",
       packing("5 -6 1", "0 1", RATA), reason="no improvement", refusal="value", balls=8, contacts=0)
expect("the same with alpha = 1 at the lower end", packing("5 -6 1", "1 2", RATA),
       reason="no improvement", refusal="value", balls=8, contacts=0)
expect("the same with alpha = 1 found by bisection of [0,2] in (x-1)(x^2-5)", packing("5 -5 -1 1", "0 2", RATA),
       reason="no improvement", refusal="value", balls=8, contacts=0)
expect("the same file with alpha = 5: not unit vectors", packing("5 -6 1", "2 6", RATA), reason="<v,v> is not 1",
       refusal="geometry", step=2, ball=0)

# --- wrong objects ------------------------------------------------------------------------------------------------------
bad = list(C16)
bad[3] = "0 0,-1 0 0 2"
expect("one ball with fifth coordinate 2: not a unit vector", packing("-2 0 1", "1 2", bad), reason="<v,v> is not 1",
       refusal="geometry", step=2, ball=3)
expect("a ball repeated: it overlaps itself", packing("-2 0 1", "1 2", C16 + [C16[5]]), reason="overlap",
       refusal="geometry", step=3, pair=[5, 8])
big = list(C16)
big[2] = "0 5/4 0 0 3/4"                       # centre e_2, 1/sin r = 5/4, cot r = 3/4: r = 53.1 degrees > 45
expect("one ball enlarged (53 degrees instead of 45): it overlaps its neighbours", packing("-2 0 1", "1 2", big),
       reason="overlap", refusal="geometry", step=3, pair=[0, 2])
small = list(C16)
small[2] = "0 5/3 0 0 4/3"                     # 1/sin r = 5/3, cot r = 4/3: r = 36.9 degrees < 45
expect("one ball shrunk (37 degrees): a packing with 6 pairs fewer", packing("-2 0 1", "1 2", small),
       reason="no improvement", refusal="value", balls=8, contacts=18)
neg = ["0,-1 0 0 0 -1", "0 0,-1 0 0 -1", "0 0 0,1 0 1"]
expect("two balls with negative fifth coordinate", packing("-2 0 1", "1 2", neg), reason="v5 + w5 < 0",
       refusal="geometry", step=3, pair=[0, 1])
expect("a ball and its complement touch; a third ball overlaps the complement",
       packing("-2 0 1", "1 2", ["0,1 0 0 0 1", "0,-1 0 0 0 -1", "0 0,1 0 0 1"]), reason="overlap", refusal="geometry",
       step=3, pair=[1, 2])
expect("a ball and its complement only: fewer than 3 balls", packing("-2 0 1", "1 2", ["0,1 0 0 0 1", "0,-1 0 0 0 -1"]),
       reason="fewer than 3 balls", refusal="geometry", balls=2, contacts=1)
# a ball of negative fifth coordinate that is a legitimate member: the complement of a small ball around -e_4 holds
# nothing else, so use three balls: the large ball B = complement of the 45-degree ball at e_1, and two small balls
# inside that 45-degree ball?  They would lie outside B's interior: v = (-alpha e_1, -1) and balls near e_1.
inner = ["0,-1 0 0 0 -1", "5/3 0 0 0 4/3", "0,1 0 0 0 1"]
expect("a large ball (negative fifth coordinate) and a ball in its complement: valid, but two more overlap",
       packing("-2 0 1", "1 2", inner), reason="overlap", refusal="geometry", step=3, pair=[1, 2])
expect("a large ball and one small ball in its complement, plus one touching from inside",
       packing("-2 0 1", "1 2", ["0,-1 0 0 0 -1", "5/3 0 0 0 4/3"]), reason="fewer than 3 balls", refusal="geometry",
       balls=2, contacts=0)

# --- tiny gaps and overlaps: b0 = (1,0,0,0,0), b1 = (-t,1,0,0,t), b2 = (-1,-1,0,0,1) with t = 1 + P - q sqrt 2 -----------
# <b0,b1> + 1 = -(P - q sqrt 2), of the sign of -(P^2 - 2 q^2) = -+1; <b0,b2> = <b1,b2> = -1


def pell(bits):
    P, q = 1, 1
    while q.bit_length() < bits:
        P, q = P + 2 * q, P + q
    return P, q


for bits in (12, 20, 40, 100):
    P, q = pell(bits)
    for P1, q1 in ((P, q), (P + 2 * q, P + q)):
        sign = P1 * P1 - 2 * q1 * q1
        b = ["1 0 0 0 0", "%d,%d 1 0 0 %d,%d" % (-(P1 + 1), q1, P1 + 1, -q1), "-1 -1 0 0 1"]
        if sign == 1:
            expect("gap of about 2^-%d (numbers of %d bits)" % (bits + 1, bits), packing("-2 0 1", "1 2", b),
                   reason="no improvement", refusal="value", balls=3, contacts=2)
        else:
            expect("overlap of about 2^-%d (numbers of %d bits)" % (bits + 1, bits), packing("-2 0 1", "1 2", b),
                   reason="overlap", refusal="geometry", step=3, pair=[0, 1])
        # the same over (x^2-2)(x-3), with t + lambda (x^2-2), lambda = (3q - P)/7: the gcd is x - 3, no root in [1,2]
        lam = "%d/7" % (3 * q1 - P1)
        b2 = ["1 0 0 0 0", "%d/7,%d,%d/7 1 0 0 %d/7,%d,%s" % (-(7 * (P1 + 1) - 2 * (3 * q1 - P1)), q1, -(3 * q1 - P1),
                                                              7 * (P1 + 1) - 2 * (3 * q1 - P1), -q1, lam), "-1 -1 0 0 1"]
        if sign == 1:
            expect("the same gap over the reducible polynomial (x^2-2)(x-3)", packing("6 -2 -3 1", "1 2", b2),
                   reason="no improvement", refusal="value", balls=3, contacts=2)
        else:
            expect("the same overlap over the reducible polynomial (x^2-2)(x-3)", packing("6 -2 -3 1", "1 2", b2),
                   reason="overlap", refusal="geometry", step=3, pair=[0, 1])

# --- the 600-cell: 120 balls of angular radius pi/10; field Q(theta), theta = 2 cos(pi/10), theta^4 = 5 theta^2 - 5;
# tau = theta^2 - 2, cot(pi/10) = theta^3 - 2 theta; v = (2 tau u, cot(pi/10)), 2 tau u_i = a + b tau = (a - 2b) + b theta^2


def cell600():
    vs = set()
    for i in range(4):
        for s in (1, -1):
            v = [(0, 0)] * 4
            v[i] = (0, 2 * s)
            vs.add(tuple(v))
    for sg in itertools.product((1, -1), repeat=4):
        vs.add(tuple((0, s) for s in sg))
    base = [(1, 1), (0, 1), (1, 0), (0, 0)]            # 2 tau (tau, 1, 1/tau, 0)/2 = (tau^2, tau, 1, 0)
    for p in itertools.permutations(range(4)):
        if sum(1 for i in range(4) for j in range(i + 1, 4) if p[i] > p[j]) % 2:
            continue
        for sg in itertools.product((1, -1), repeat=3):
            v = [None] * 4
            for slot in range(4):
                a, b = base[slot]
                s = (list(sg) + [1])[slot]
                v[p[slot]] = (s * a, s * b)
            vs.add(tuple(v))
    assert len(vs) == 120
    out = []
    for v in sorted(vs):
        out.append(" ".join(("%d,0,%d" % (a - 2 * b, b)) if b else "%d" % a for a, b in v) + " 0,-2,0,1")
    return out


C600 = cell600()
expect("600-cell: 120 balls, 720 touching pairs", packing("5 0 -5 0 1", "3/2 2", C600), reason="no improvement",
       refusal="value", balls=120, contacts=720, pairs=7140, value=2 * 720 * 607 - 120 * 7656)
expect("600-cell against the record 11.99: accepted", packing("5 0 -5 0 1", "3/2 2", C600), "accepted",
       rec=record(record_numerator=1199, record_denominator=100), balls=120, contacts=720, average="12/1")
# the conjugate vectors are unit vectors too, but with negative fifth coordinate (balls larger than a hemisphere)
expect("600-cell with the other positive root of the polynomial: the conjugate balls overlap",
       packing("5 0 -5 0 1", "1 3/2", C600), reason="v5 + w5 < 0", refusal="geometry", step=3)
one_off = list(C600)
t = one_off[17].split(" ")
t[4] = "0,-2,0,2"
one_off[17] = " ".join(t)
expect("600-cell, one coefficient changed by 1", packing("5 0 -5 0 1", "3/2 2", one_off), reason="<v,v> is not 1",
       refusal="geometry", step=2, ball=17)
expect("600-cell, one ball twice", packing("5 0 -5 0 1", "3/2 2", C600 + [C600[100]]), reason="overlap",
       refusal="geometry", step=3, pair=[100, 120])
expect("600-cell without one ball: 119 balls, 708 pairs", packing("5 0 -5 0 1", "3/2 2", C600[1:]),
       reason="no improvement", refusal="value", balls=119, contacts=708)
# the same balls over the generator 10^9 theta: coefficients r_k / 10^(9k), far too large for 64-bit products


def scaled(ball):
    out = []
    for c in ball.split(" "):
        out.append(",".join(x if (k == 0 or x == "0") else "%s/1%s" % (x, "0" * (9 * k)) for k, x in enumerate(c.split(","))))
    return " ".join(out)


BIG = packing("5%s 0 -5%s 0 1" % ("0" * 36, "0" * 18), "15%s 2%s" % ("0" * 8, "0" * 9), [scaled(b) for b in C600])
expect("600-cell over the generator 10^9 theta (numbers too large for 64 bits): exact rationals", BIG,
       reason="no improvement", refusal="value", balls=120, contacts=720, arithmetic="exact rationals")

# the same balls over the generator 3 theta (x^4 - 45x^2 + 405): larger integers, still within 64 bits


def over(scale, ball):
    out = []
    for c in ball.split(" "):
        out.append(",".join(x if (k == 0 or x == "0") else "%s/%d" % (x, scale ** k) for k, x in enumerate(c.split(","))))
    return " ".join(out)


expect("600-cell over the generator 3 theta", packing("405 0 -45 0 1", "9/2 6", [over(3, b) for b in C600]),
       reason="no improvement", refusal="value", balls=120, contacts=720)
expect("600-cell over the generator theta/2 (non-monic polynomial 16x^4 - 20x^2 + 5)",
       packing("5 0 -20 0 16", "3/4 1", [" ".join(",".join(str(int(x) * 2 ** k) for k, x in enumerate(c.split(",")))
                                                  for c in b.split(" ")) for b in C600]),
       reason="no improvement", refusal="value", balls=120, contacts=720)

# --- the polynomial times (x - 10^9): the same alpha in the same interval, the same packing ------------------------
# (review of the pull request). Over f (x - 10^9) the powers x^5, x^6 reduced modulo it have coefficients of about
# 5 10^9 and 5 10^18, so the bound for the 64-bit way passes 2^62 (63 bits for the 600-cell, 84 for the answer of
# evidence/). A file small enough for the exact way is decided as before (the first exact zero test finds the factor
# f and the check goes on over it); a file that needs the 64-bit way is refused at once, and this refusal is a limit of
# the checker, not a statement about the packing.


def times_x_minus(poly, r):
    """The coefficients of (sum c_k x^k)(x - r), lowest degree first, as a 'poly' line would have them."""
    c = [int(x) for x in poly.split()]
    out = [0] * (len(c) + 1)
    for k, x in enumerate(c):
        out[k + 1] += x
        out[k] -= r * x
    return " ".join(str(x) for x in out)


P600X = times_x_minus("5 0 -5 0 1", 10 ** 9)
expect("600-cell over f (x - 10^9), small enough for the exact way: the normal verdict",
       packing(P600X, "3/2 2", C600), reason="no improvement", refusal="value", balls=120, contacts=720)
expect("the same when the exact way is not admitted (as for a large file): refused at the limit for the numbers",
       packing(P600X, "3/2 2", C600), reason="numbers too large" if HAVE_NUMPY else "numpy is needed",
       verdict="refused" if HAVE_NUMPY else "error", refusal="limit" if HAVE_NUMPY else None,
       rec=record(limits={"max_slow_work": 100000}), **({"coefficient_bound_bits": 63} if HAVE_NUMPY else {}))

# six balls that miss b0 = (1,0,0,0,0) by 2^-25: the 64-bit bounds cannot decide these pairs. Two of the six that
# use different coordinates overlap, (1, 3) first
P, q = pell(24)
if P * P - 2 * q * q != 1:
    P, q = P + 2 * q, P + q
T6 = ["1 0 0 0 0"] + ["%d,%d %s %d,%d" % (-(P + 1), q, mid, P + 1, -q)
                      for mid in ("1 0 0", "-1 0 0", "0 1 0", "0 -1 0", "0 0 1", "0 0 -1")]
expect("six balls at 2^-25 from a seventh, and an overlap among them", packing("-2 0 1", "1 2", T6), reason="overlap",
       refusal="geometry", step=3, pair=[1, 3])
if HAVE_NUMPY:
    # the 64-bit step proves the overlap (1, 3) and leaves the 6 pairs (0, j) to the exact routine: with a limit of 5
    # pairs the proven overlap is the verdict, not the limit
    expect("the same with a limit of 5 pairs for the exact routine: the overlap proven by the 64-bit step",
           packing("-2 0 1", "1 2", T6), reason="overlap", refusal="geometry", step=3, pair=[1, 3],
           rec=record(limits={"max_exact_pairs": 5}))
    expect("the same with a limit of 6 pairs", packing("-2 0 1", "1 2", T6), reason="overlap", refusal="geometry",
           step=3, pair=[1, 3], rec=record(limits={"max_exact_pairs": 6}))
    expect("three of these balls (two pairs for the exact routine, no overlap) with a limit of 1 pair: the limit",
           packing("-2 0 1", "1 2", T6[:3]), reason="too many pairs", refusal="limit",
           rec=record(limits={"max_exact_pairs": 1}))
expect("a common denominator above the limit of the record", packing("-2 0 1", "1 2", C16[:7] + ["0 0 0 0,-1/3 1"]),
       reason="least common denominator", refusal="limit", rec=record(limits={"max_denominator_bits": 1}))

# --- malformed files ----------------------------------------------------------------------------------------------------
GOOD = packing("-2 0 1", "1 2", C16)
for name, text, why, kind in (
        ("no poly line", GOOD.replace("poly", "polynomial"), "first data line", "format"),
        ("constant polynomial", GOOD.replace("poly -2 0 1", "poly 5"), "first data line", "format"),
        ("leading coefficient 0", GOOD.replace("poly -2 0 1", "poly -2 0 1 0"), "leading coefficient", "format"),
        ("degree above the limit", GOOD.replace("poly -2 0 1", "poly -2 0 1 0 0 0 0 0 0 1"), "degree 9", "limit"),
        ("leading coefficient 0 after 9 coefficients", GOOD.replace("poly -2 0 1", "poly -2 0 1 0 0 0 0 0 0 0"),
         "leading coefficient", "format"),
        ("interval with one number", GOOD.replace("interval 1 2", "interval 1"), "second data line", "format"),
        ("interval with lo = hi", GOOD.replace("interval 1 2", "interval 2 2"), "lo < hi", "format"),
        ("interval reversed", GOOD.replace("interval 1 2", "interval 2 1"), "lo < hi", "format"),
        ("n missing", GOOD.replace("n 8\n", ""), "third data line", "format"),
        ("n too small for the lines", GOOD.replace("n 8", "n 7"), "announces 7 balls and has 8", "format"),
        ("n too large for the lines", GOOD.replace("n 8", "n 9"), "announces 9 balls and has 8", "format"),
        ("n = 0", "poly -2 0 1\ninterval 1 2\nn 0\n", "0 balls", "geometry"),
        ("n negative", "poly -2 0 1\ninterval 1 2\nn -1\n", "-1 balls", "format"),
        ("n above the limit", GOOD.replace("n 8", "n 60001"), "60001 balls", "limit"),
        ("n of 10 digits", GOOD.replace("n 8", "n 1000000000"), "at most 9 digits", "limit"),
        ("four coordinates", GOOD.replace("0,1 0 0 0 1", "0,1 0 0 1"), "five coordinates", "format"),
        ("six coordinates", GOOD.replace("0,1 0 0 0 1", "0,1 0 0 0 0 1"), "five coordinates", "format"),
        ("three coefficients for degree 2", GOOD.replace("0,1 0 0 0 1", "0,1,0 0 0 0 1"), "more than 2 coefficients",
         "format"),
        ("empty coefficient", GOOD.replace("0,1 0 0 0 1", "0,,1 0 0 0 1"), "more than 2 coefficients", "format"),
        ("trailing comma", GOOD.replace("0,1 0 0 0 1", "0, 0 0 0 1"), "not a plain integer", "format"),
        ("plus sign", GOOD.replace("0,1 0 0 0 1", "0,+1 0 0 0 1"), "not a plain integer", "format"),
        ("leading zero", GOOD.replace("0,1 0 0 0 1", "0,01 0 0 0 1"), "not a plain integer", "format"),
        ("minus zero", GOOD.replace("0,1 0 0 0 1", "-0,1 0 0 0 1"), "not a plain integer", "format"),
        ("decimal point", GOOD.replace("0,1 0 0 0 1", "0,1.0 0 0 0 1"), "not a plain integer", "format"),
        ("exponent", GOOD.replace("0,1 0 0 0 1", "0,1e0 0 0 0 1"), "not a plain integer", "format"),
        ("denominator 0", GOOD.replace("0,1 0 0 0 1", "0,1/0 0 0 0 1"), "denominator 0", "format"),
        ("negative denominator", GOOD.replace("0,1 0 0 0 1", "0,1/-1 0 0 0 1"), "without sign", "format"),
        ("two slashes", GOOD.replace("0,1 0 0 0 1", "0,1/1/1 0 0 0 1"), "not a plain integer", "format"),
        ("41 digits", GOOD.replace("0,1 0 0 0 1", "0,1 0 0 0 %s/%s" % ("1" * 41, "1" * 41)), "at most 40 digits",
         "limit"),
        ("41 digits with a leading zero", GOOD.replace("0,1 0 0 0 1", "0,1 0 0 0 0%s" % ("1" * 40)),
         "not a plain integer", "format"),
        ("a letter", GOOD.replace("0,1 0 0 0 1", "0,x 0 0 0 1"), "not a plain integer", "format"),
        ("empty file", "", "empty file", "format"),
        ("comments only", "# nothing\n\n# here\n", "no data line", "format"),
        ("a byte above 0x7E", GOOD.encode("ascii") + b"# caf\xe9\n", "only printable ASCII", "format"),
        ("a NUL byte", GOOD.encode("ascii") + b"\x00\n", "only printable ASCII", "format"),
        ("a lone CR", GOOD.replace("\n", "\r"), "only printable ASCII", "format"),
        ("a line of 5000 characters", GOOD + "# " + "x" * 5000 + "\n", "longer than 4096", "limit"),
):
    expect("malformed: " + name, text, reason=why, refusal=kind)
expect("file above the size limit", GOOD + "# padding\n" * 300, reason="file too large", refusal="limit",
       rec=record(limits={"max_bytes": 2000}))
expect("more lines than the limit", GOOD, reason="more than 5 lines", refusal="limit", rec=record(limits={"max_lines": 5}))
expect("a directory instead of a file", None, reason="", refusal="format", path=TMP)
expect("a missing file", None, reason="cannot be opened", refusal="format", path=os.path.join(TMP, "no-such-file"))
expect("a record for another program", GOOD, "error", reason="is for program", rec=record(program="words"))
expect("a record whose fraction is not two integers", GOOD, "error", reason="record needs integers",
       rec=record(record_numerator=11.9, record_denominator=1))
expect("large numbers and more balls than the slow path admits", BIG,
       reason="numbers too large" if HAVE_NUMPY else "numpy is needed", verdict="refused" if HAVE_NUMPY else "error",
       refusal="limit" if HAVE_NUMPY else None, rec=record(limits={"max_slow_work": 100000}))

# --- the limits under limits inherited from a runner (review of the pull request) -----------------------------------
# A process may lower its hard limits but not raise them. The checker asks for (240, 245) s of CPU and, on top of the
# address space in use at start-up, (2048, 2304) MiB; under an inherited (242, 242) the request as a whole used to
# fail and leave the soft limit at 242. lower_limit() is tested in a fresh interpreter for each case, since a hard
# limit that the test lowers cannot be raised again. Address-space limits are written in MiB above that start-up.
LOWER = r'''
INF = resource.RLIM_INFINITY
w = resource.RLIMIT_CPU if what == "CPU" else resource.RLIMIT_AS
base = bp.address_space() if what == "AS" else 0
def lim(x):
    return INF if x is None else base + (x << 20) if what == "AS" else x
def back(x):
    if x == INF or x < 0:
        return None
    return (x - base) >> 20 if what == "AS" else x
try:
    resource.setrlimit(w, (lim(inherited[0]), lim(inherited[1])))
except (ValueError, OSError) as e:
    print(json.dumps({"skip": "the test itself runs under tighter limits: %s" % e}))
    sys.exit(0)
got = bp.lower_limit(w, lim(ask[0]), lim(ask[1]))
print(json.dumps([back(got)] + [back(x) for x in resource.getrlimit(w)]))
'''


def lower_case(name, what, inherited, ask, want):
    """want: [the soft limit lower_limit() returns, the soft and the hard limit then in force]."""
    unit(name, "what, inherited, ask = %r, %r, %r\n" % (what, inherited, ask) + LOWER, want)


def can_inherit(what, hard):
    """True if this process may give a child the hard limit `hard` (it is not itself under a tighter one)."""
    h = resource.getrlimit(what)[1]
    return h == resource.RLIM_INFINITY or h < 0 or h >= hard


if resource is None:
    print("skip  the limit set-up (no resource module on this platform)")
else:
    lower_case("CPU limit inherited as (242, 242), ours (240, 245): (240, 242)", "CPU", (242, 242), (240, 245),
               [240, 240, 242])
    lower_case("CPU limit inherited as (100, 300): the tighter soft limit 100 is kept", "CPU", (100, 300), (240, 245),
               [100, 100, 245])
    lower_case("no inherited CPU limit: (240, 245)", "CPU", (None, None), (240, 245), [240, 240, 245])
    lower_case("CPU limit inherited as (200, 200): (199, 200), so that SIGXCPU comes before the kill at 200 s", "CPU",
               (200, 200), (240, 245), [199, 199, 200])
    lower_case("CPU limit inherited as (240, 240): (239, 240)", "CPU", (240, 240), (240, 245), [239, 239, 240])
    if LINUX:
        lower_case("address space inherited as +(2176, 2176) MiB, ours +(2048, 2304): +(2048, 2176)", "AS",
                   (2176, 2176), (2048, 2304), [2048, 2048, 2176])
        lower_case("address space inherited as +(1024, 4096) MiB: the tighter soft limit is kept", "AS",
                   (1024, 4096), (2048, 2304), [1024, 1024, 2304])
        lower_case("no inherited address-space limit: +(2048, 2304) MiB", "AS", (None, None), (2048, 2304),
                   [2048, 2048, 2304])
        lower_case("address space inherited as +(1536, 1536) MiB, below our soft limit", "AS", (1536, 1536),
                   (2048, 2304), [1536, 1536, 1536])
    else:
        print("skip  lower_limit() for the address space, 4 cases (Linux only: this platform cannot set it)")
    # a platform that ignores setrlimit: tolerated where STRICT_LIMITS is off, a set-up error where it is on (Linux)
    unit("a limit that cannot be set: tolerated off Linux, a set-up error (Unusable) on Linux", r'''
try:
    resource.setrlimit(resource.RLIMIT_CPU, (300, 300))
except (ValueError, OSError) as e:
    print(json.dumps({"skip": "the test itself runs under a CPU limit below 300 s: %s" % e}))
    sys.exit(0)
resource.setrlimit = lambda what, limits: None
out = []
for strict in (False, True):
    bp.STRICT_LIMITS = strict
    try:
        out.append(bp.enforce_limit("CPU time", resource.RLIMIT_CPU, 240, 245, "s"))
    except bp.Unusable as e:
        out.append(str(e))
print(json.dumps(out))
''', [300, "set-up error: the CPU time limit cannot be enforced: asked for a soft limit of 240 s, the limit in force "
           "is 300 s"])

    # the whole checker: the reviewer's measurement, the limits in force when the file is read
    WATCH = r'''
INF = resource.RLIM_INFINITY
base = bp.address_space()
try:
    resource.setrlimit(resource.RLIMIT_CPU, (242, 242))
    if base is not None:
        resource.setrlimit(resource.RLIMIT_AS, (base + (2176 << 20),) * 2)
except (ValueError, OSError) as e:
    print(json.dumps({"skip": "the test itself runs under tighter limits: %s" % e}))
    sys.exit(0)
read_lines = bp.read_lines
def watched(*args):
    seen = {"cpu": list(resource.getrlimit(resource.RLIMIT_CPU))}
    if base is not None:
        seen["as_mib"] = [(x - base) >> 20 for x in resource.getrlimit(resource.RLIMIT_AS)]
    sys.stderr.write(json.dumps(seen) + "\n")
    return read_lines(*args)
bp.read_lines = watched
'''

    def watched_ok(seen):
        """CPU (240, 242); on Linux the address space at most 2048 MiB (and some pages) above the start-up of the
        watching code, under the inherited hard limit 2176 MiB above it, which is kept."""
        if not isinstance(seen, dict) or seen.get("cpu") != [240, 242]:
            return False
        if not LINUX:
            return True
        s, h = seen.get("as_mib", [None, None])
        return h == 2176 and s is not None and 2047 <= s <= 2112

    if can_inherit(resource.RLIMIT_CPU, 242):
        expect("16-cell; limits inherited as CPU (242, 242) s%s: in force when the file is read: CPU (240, 242)%s"
               % ((", address space +(2176, 2176) MiB", ", address space +(2048, 2176)") if LINUX else ("", "")),
               GOOD, reason="no improvement", refusal="value", contacts=24, via=WATCH, side=watched_ok)

        def inherit_cpu():
            resource.setrlimit(resource.RLIMIT_CPU, (242, 242))
        expect("16-cell under an inherited CPU limit of (242, 242) s: the normal verdict", GOOD, reason="no improvement",
               refusal="value", contacts=24, inherit=inherit_cpu)
    else:
        print("skip  the checker under an inherited CPU limit of (242, 242) s (this test runs under a tighter one)")
    if not LINUX:
        print("skip  the address-space part of the check above (Linux only)")
    # a set-up error ends the run as "error" (exit 2), with no "refusal"
    if can_inherit(resource.RLIMIT_CPU, 300):
        def inherit_300():
            resource.setrlimit(resource.RLIMIT_CPU, (300, 300))
        expect("the checker where setrlimit has no effect, with the strict set-up of Linux: a set-up error", GOOD,
               "error", reason="set-up error: the CPU time limit cannot be enforced: asked for a soft limit of 240 s, "
               "the limit in force is 300 s", inherit=inherit_300,
               via="bp.STRICT_LIMITS = True\nresource.setrlimit = lambda what, limits: None\n")
    else:
        print("skip  the set-up error for the CPU limit (this test runs under a CPU limit below 300 s)")
    expect("the checker where /proc/self/statm cannot be read, with the strict set-up of Linux: a set-up error", GOOD,
           "error", reason="set-up error: the address space in use cannot be read (/proc/self/statm)",
           via="bp.STRICT_LIMITS = True\nbp.address_space = lambda: None\n")
    # a memory error: the soft limit goes up to the hard limit in force as getrlimit reads it, not to a constant
    # (here getrlimit says (1, 3) GiB), and a failure there does not hide the verdict
    MEMORY = r'''
real_get, real_set = resource.getrlimit, resource.setrlimit
def get(what):
    return (1 << 30, 3 << 30) if what == resource.RLIMIT_AS else real_get(what)
def set_(what, limits):
    if what == resource.RLIMIT_AS:
        sys.stderr.write(json.dumps(list(limits)) + "\n")
    else:
        real_set(what, limits)
resource.getrlimit, resource.setrlimit = get, set_
def no_memory(rec, lines):
    raise MemoryError
bp.check = no_memory
'''
    expect("a memory error: the soft limit is raised to the hard limit in force, as getrlimit reads it", GOOD,
           reason="memory limit (", refusal="limit", via=MEMORY, side=lambda s: s == [3 << 30, 3 << 30])
    expect("a memory error where getrlimit fails as well: the verdict is still written", GOOD,
           reason="memory limit (2048 MB) reached", refusal="limit", via=r'''
def no_memory(rec, lines):
    def broken(what):
        raise MemoryError
    resource.getrlimit = broken
    raise MemoryError
bp.check = no_memory
''')

# --- precision(): the bound that its docstring states (review of the pull request) ---------------------------------
unit("precision(): the reviewer's case cmax = [2], amax = [2] gives K = 59, sh = 0, and sum cmax amax 2^K <= 2^61",
     r'''
import types
K, sh = bp.FastTables.precision(types.SimpleNamespace(amax=[2]), [2])
SAFE = bp.INT64_SAFE >> 1
print(json.dumps([K, sh, 2 * 2 << K <= SAFE, ((2 >> sh) + 1) * 2 << K <= SAFE]))
''', [59, 0, True, False])
unit("precision(): the bound of its docstring on 6000 random blocks (seed 6129), each of its three cases often", r'''
import random, types
SAFE = bp.INT64_SAFE >> 1                                 # 2^61
def case(cmax, amax):
    """Which case of the docstring of precision() holds, or what is wrong."""
    r = bp.FastTables.precision(types.SimpleNamespace(amax=amax), cmax)
    kept = [(c, a) for c, a in zip(cmax, amax) if c]
    small = sum(a for c, a in kept) <= SAFE
    if r is None:
        return "none" if not small else "None, although alpha is small enough"
    K, sh = r
    w = sum(c * a for c, a in kept)
    if not small:
        return "a sign step, although alpha is too large"
    if sh == 0:
        if not 0 <= K <= 60 or w << K > SAFE:
            return "sh = 0 and the bound fails"
        if K < 60 and w << (K + 1) <= SAFE:
            return "sh = 0 and K is not the largest"
        return "exact"
    if K != 0 or w <= SAFE:
        return "sh >= 1, although K = 0 and sh = 0 would do"
    if sum(((c >> sh) + 1) * a for c, a in kept) > SAFE:
        return "sh >= 1 and the bound fails"
    if sh > 1 and sum(((c >> (sh - 1)) + 1) * a for c, a in kept) <= SAFE:
        return "sh >= 1 and sh is not the smallest"
    return "shifted"
rng = random.Random(6129)
cases = [([0], [2]), ([1], [2]), ([1 << 59], [2]), ([(1 << 59) + 1], [2]), ([(1 << 62) - 1], [2]),
         ([(1 << 62) - 1, 0, 5], [2, 1 << 61, 3]), ([3, 0], [2, (1 << 61) - 1]), ([3, 1], [2, (1 << 61) - 1])]
for _ in range(6000 - len(cases)):
    dm = rng.randint(1, 8)
    cbits, abits = rng.choice((4, 20, 40, 58, 62)), rng.choice((2, 10, 30, 50, 61, 62, 64, 66))
    cmax = [rng.getrandbits(rng.randint(0, cbits)) if rng.random() < 0.8 else 0 for _ in range(dm)]
    amax = [2] + [1 + rng.getrandbits(rng.randint(abits // 2, abits)) for _ in range(dm - 1)]
    cases.append((cmax, amax))
counts, wrong = {}, []
for cmax, amax in cases:
    c = case(cmax, amax)
    counts[c] = counts.get(c, 0) + 1
    if c not in ("none", "exact", "shifted") and len(wrong) < 5:
        wrong.append([cmax, amax, c])
print(json.dumps({"wrong": wrong, "each case at least 200 times": all(counts.get(c, 0) >= 200
                                                                      for c in ("none", "exact", "shifted"))}))
''', {"wrong": [], "each case at least 200 times": True})
unit("precision() assumes |L[k]|, |U[k]| <= amax[k] 2^K: true for K = 0 to 60 over 8 fields", r'''
from fractions import Fraction as F
ok = []
for f, lo, hi in (([-2, 0, 1], F(1), F(2)), ([5, 0, -5, 0, 1], F(3, 2), F(2)), ([5, 0, -5, 0, 1], F(1), F(3, 2)),
                  ([5, 0, -20, 0, 16], F(3, 4), F(1)), ([-2, 0, 1], F(-2), F(-1)), ([405, 0, -45, 0, 1], F(9, 2), F(6)),
                  ([5, -6, 1], F(0), F(1)), ([6, 0, -5, 0, 1], F(1), F(3, 2))):
    alpha = bp.Alpha(f, lo, hi)
    dm = len(alpha.m) - 1
    low, high = bp.power_bounds(alpha, dm, 0)
    amax = [max(abs(l), abs(u)) + 1 for l, u in zip(low, high)]      # as FastTables computes it
    good = True
    for K in range(61):
        L, U = bp.power_bounds(alpha, dm, K)
        good = good and all(L[k] <= U[k] and abs(L[k]) <= amax[k] << K and abs(U[k]) <= amax[k] << K
                            for k in range(dm))
    ok.append(good)
print(json.dumps(ok))
''', [True] * 8)

# --- the answer of evidence/ ----------------------------------------------------------------------------------------------
if os.path.exists(ANSWER) and HAVE_NUMPY:
    expect("the 25,599-ball packing of evidence/: accepted", None, "accepted", path=ANSWER, balls=25599,
           contacts=161439, value=1002, average="107626/8533", pairs=327641601)
    with open(ANSWER, encoding="ascii") as f:
        text = f.read()
    lines = text.split("\n")
    lines[2000] = lines[2000][:-1] + ("7" if lines[2000][-1] != "7" else "8")
    expect("the same with one digit changed", "\n".join(lines), reason="<v,v> is not 1", refusal="geometry", step=2,
           ball=1997)
    del lines[2000]
    lines[2] = "n 25598"
    expect("the same with one ball left out: still a packing, below the record", "\n".join(lines),
           reason="no improvement", refusal="value", balls=25598)
    assert text.startswith("poly 5 0 -5 0 1\n")
    expect("the answer over f (x - 10^9): the same packing, refused at the limit for the numbers (84 bits)",
           text.replace("poly 5 0 -5 0 1\n", "poly %s\n" % P600X, 1), reason="numbers too large", refusal="limit",
           coefficient_bound_bits=84)
    expect("the answer with 1 s of CPU: a clean refusal", None, reason="time limit (1 s of CPU", refusal="limit",
           path=ANSWER, rec=record(limits={"cpu_seconds": 1}))
    if resource is not None and can_inherit(resource.RLIMIT_CPU, 2):
        def inherit_cpu_2():                        # soft = hard, as `ulimit -t 2` sets it
            resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
        expect("the answer under an inherited CPU limit of (2, 2) s: (1, 2), a clean refusal at 1 s", None,
               reason="time limit (1 s of CPU", refusal="limit", path=ANSWER, inherit=inherit_cpu_2)
    else:
        print("skip  the answer under an inherited CPU limit of (2, 2) s (no resource module, or a tighter limit)")
    if LINUX:                                       # where the address-space limit can be set
        expect("the answer with 16 MB of memory: a clean refusal", None, reason="memory limit", refusal="limit",
               path=ANSWER, rec=record(limits={"memory_mb": 16}))
        # The baseline is taken in the checker's own interpreter (numpy imported by the checker, with one OpenBLAS
        # thread), just before main() takes its own, so the inherited hard limit is the tighter one and is in force.
        INHERIT_AS = r'''
base = bp.address_space()
if base is None:
    print(json.dumps({"skip": "the address space in use cannot be read"}))
    sys.exit(0)
try:
    resource.setrlimit(resource.RLIMIT_AS, (base + (2176 << 20),) * 2)
except (ValueError, OSError) as e:
    print(json.dumps({"skip": "the test itself runs under a tighter address-space limit: %s" % e}))
    sys.exit(0)
read_lines = bp.read_lines
def watched(*args):
    sys.stderr.write(json.dumps([(x - base) >> 20 for x in resource.getrlimit(resource.RLIMIT_AS)]) + "\n")
    return read_lines(*args)
bp.read_lines = watched
'''
        expect("the answer under an inherited address-space limit of +(2176, 2176) MiB: accepted, under +(2048, 2176)",
               None, "accepted", path=ANSWER, balls=25599, contacts=161439, value=1002, via=INHERIT_AS,
               side=lambda s: isinstance(s, list) and s[1] == 2176 and 2047 <= s[0] <= 2112)
    else:
        print("skip  the answer with 16 MB of memory, and under an inherited address-space limit (Linux only: this "
              "platform cannot set the limit)")
else:
    print("skip  the answer of evidence/ (%s)" % ("numpy is not installed" if os.path.exists(ANSWER) else "not in this checkout"))

shutil.rmtree(TMP, ignore_errors=True)
print("%d checks, %d failed%s" % (COUNT[0], len(FAILED), "" if not FAILED else ": " + "; ".join(FAILED)))
sys.exit(1 if FAILED else 0)
