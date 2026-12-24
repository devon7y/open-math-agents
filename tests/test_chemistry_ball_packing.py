"""Tests of tools/chemistry/ball_packing.py (the checker of ball-packing-average-coordination-above-12-6129).

    python3 -I tests/test_chemistry_ball_packing.py            about 15 s with numpy (the last tests read the 25,599-ball
                                                                answer of evidence/, if it is there); Python 3.10+

Known packings whose numbers of touching pairs are classical (the 16-cell: 8 balls, 24 pairs; the 600-cell: 120
balls, 720 pairs), the same against a moved record (the accepting path), wrong objects off by one number, pairs
that miss or overlap by 2^-13 to 2^-101 (decided by the exact routine), reducible and non-monic polynomials,
a rational alpha, roots at the ends of the interval, intervals with no root or two roots, balls with negative
fifth coordinate, other generators of the same field, malformed and oversized files, and the limits of the record.
"""
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.realpath(os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))
CHECKER = os.path.join(ROOT, "tools", "chemistry", "ball_packing.py")
PID = "ball-packing-average-coordination-above-12-6129"
RECORD = os.path.join(ROOT, "tools", "chemistry", "records", PID + ".json")
ANSWER = os.path.join(ROOT, "evidence", "chemistry", PID, "devon7y-1", "answer.txt")
TMP = tempfile.mkdtemp(prefix="ball-packing-test-")
FAILED = []
COUNT = [0]

try:
    import numpy  # noqa: F401
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False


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


def run(text, rec=None, path=None):
    if path is None:
        path = os.path.join(TMP, "answer-%d.txt" % COUNT[0])
        with open(path, "wb") as f:
            f.write(text if isinstance(text, bytes) else text.encode("ascii"))
    p = subprocess.run([sys.executable, "-I", CHECKER, rec or RECORD, path], capture_output=True, timeout=900)
    lines = p.stdout.decode("ascii", "replace").strip().split("\n")
    try:
        v = json.loads(lines[-1])
    except ValueError:
        v = {"verdict": "NO JSON", "reason": p.stdout[-200:].decode("ascii", "replace") + p.stderr[-300:].decode("ascii", "replace")}
    v["_exit"] = p.returncode
    v["_lines"] = len(lines)
    return v


def expect(name, text, verdict="refused", reason="", rec=None, path=None, **fields):
    COUNT[0] += 1
    v = run(text, rec, path)
    code = {"accepted": 0, "refused": 1, "error": 2}.get(verdict)
    ok = v.get("verdict") == verdict and v["_exit"] == code and v["_lines"] == 1 and reason in v.get("reason", "")
    for k, want in fields.items():
        ok = ok and v.get(k) == want
    print("%s  %s" % ("ok  " if ok else "FAIL", name))
    if not ok:
        FAILED.append(name)
        print("      wanted %s %r %s; got %s" % (verdict, reason, fields, {k: x for k, x in v.items() if k != "file_sha256"}))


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
       reason="no improvement", balls=8, contacts=24, value=2 * 24 * 607 - 8 * 7656, average="6/1")
expect("16-cell against the record 5: accepted", packing("-2 0 1", "1 2", C16), "accepted",
       rec=record(record_numerator=5, record_denominator=1), balls=8, contacts=24, value=8)
expect("16-cell against the record 6: a tie is refused", packing("-2 0 1", "1 2", C16), reason="no improvement",
       rec=record(record_numerator=6, record_denominator=1), value=0)
expect("16-cell against the record 47/8", packing("-2 0 1", "1 2", C16), "accepted",
       rec=record(record_numerator=47, record_denominator=8), value=2 * 24 * 8 - 8 * 47)
expect("16-cell with CRLF line ends, comments and blank lines",
       packing("-2 0 1", "1 2", C16).replace("\n", "\r\n# a comment\r\n\r\n"), reason="no improvement", contacts=24)
expect("16-cell, the same numbers as fractions not in lowest terms",
       packing("-2 0 1", "2/2 4/2", [b.replace("0,1", "0/5,3/3").replace("0,-1", "0,-7/7") for b in C16]),
       reason="no improvement", contacts=24)
expect("16-cell, non-monic polynomial 6x^2 - 12", packing("-12 0 6", "1 2", C16), reason="no improvement", contacts=24)
expect("16-cell, polynomial with a negative leading coefficient", packing("2 0 -1", "1 2", C16),
       reason="no improvement", contacts=24)
expect("16-cell, alpha = -sqrt 2 in [-2,-1]", packing("-2 0 1", "-2 -1", C16), reason="no improvement", contacts=24)
expect("16-cell, polynomial (x^2-2)^2 (not squarefree)", packing("4 0 -4 0 1", "1 2", C16),
       reason="no improvement", contacts=24)
expect("16-cell, reducible polynomial (x^2-2)(x^2-3)", packing("6 0 -5 0 1", "1 3/2", C16),
       reason="no improvement", contacts=24)
# the number 1 written as 1 + (alpha^2 - 2), and sqrt 2 as alpha + (alpha^3 - 2 alpha): nonzero polynomials that
# vanish at alpha, so the zero tests need the gcd with the polynomial
HID = cross(alpha="0,-1,0,1", one="-1,0,1")
expect("16-cell over (x^2-2)(x^2-3), coordinates not reduced", packing("6 0 -5 0 1", "1 3/2", HID),
       reason="no improvement", balls=8, contacts=24)
expect("the same file with the interval around sqrt 3: not unit vectors", packing("6 0 -5 0 1", "3/2 2", HID),
       reason="<v,v> is not 1", step=2, ball=0)
expect("16-cell, alpha = sqrt 2 as a root of (x^2-2)(x-7) with [1,7]: two roots", packing("14 -2 -7 1", "1 7", C16),
       reason="contains 2 real roots", step=1)
expect("interval without a root", packing("-2 0 1", "3/2 2", C16), reason="contains 0 real roots", step=1)
expect("interval with both roots", packing("-2 0 1", "-2 2", C16), reason="contains 2 real roots", step=1)
expect("polynomial without real roots", packing("1 0 1", "-2 2", C16), reason="contains 0 real roots", step=1)
# a rational alpha: alpha = 1; balls (+-(alpha + 1/3) e_i... are not unit; use v = (+-x e_i, t) with x = 5/3, t = 4/3
RAT = [" ".join(c) for c in ([s + "5/3" if j == i else "0" for j in range(4)] + ["4/3"]
                             for i in range(4) for s in ("", "-"))]
expect("rational coordinates only (alpha = 1 is not used): 8 balls with <v,w> = -16/9",
       packing("-1 1", "0 2", RAT), reason="no improvement", balls=8, contacts=0)
RATA = cross(alpha="0,5/3", one="1/3,1")           # 5/3 = (5/3) alpha and 4/3 = 1/3 + alpha when alpha = 1
expect("the same balls written with alpha = 1, the upper end of the interval, in (x-1)(x-5)",
       packing("5 -6 1", "0 1", RATA), reason="no improvement", balls=8, contacts=0)
expect("the same with alpha = 1 at the lower end", packing("5 -6 1", "1 2", RATA),
       reason="no improvement", balls=8, contacts=0)
expect("the same with alpha = 1 found by bisection of [0,2] in (x-1)(x^2-5)", packing("5 -5 -1 1", "0 2", RATA),
       reason="no improvement", balls=8, contacts=0)
expect("the same file with alpha = 5: not unit vectors", packing("5 -6 1", "2 6", RATA), reason="<v,v> is not 1",
       step=2, ball=0)

# --- wrong objects ------------------------------------------------------------------------------------------------------
bad = list(C16)
bad[3] = "0 0,-1 0 0 2"
expect("one ball with fifth coordinate 2: not a unit vector", packing("-2 0 1", "1 2", bad), reason="<v,v> is not 1",
       step=2, ball=3)
expect("a ball repeated: it overlaps itself", packing("-2 0 1", "1 2", C16 + [C16[5]]), reason="overlap", step=3,
       pair=[5, 8])
big = list(C16)
big[2] = "0 5/4 0 0 3/4"                       # centre e_2, 1/sin r = 5/4, cot r = 3/4: r = 53.1 degrees > 45
expect("one ball enlarged (53 degrees instead of 45): it overlaps its neighbours", packing("-2 0 1", "1 2", big),
       reason="overlap", step=3, pair=[0, 2])
small = list(C16)
small[2] = "0 5/3 0 0 4/3"                     # 1/sin r = 5/3, cot r = 4/3: r = 36.9 degrees < 45
expect("one ball shrunk (37 degrees): a packing with 6 pairs fewer", packing("-2 0 1", "1 2", small),
       reason="no improvement", balls=8, contacts=18)
neg = ["0,-1 0 0 0 -1", "0 0,-1 0 0 -1", "0 0 0,1 0 1"]
expect("two balls with negative fifth coordinate", packing("-2 0 1", "1 2", neg), reason="v5 + w5 < 0", step=3,
       pair=[0, 1])
expect("a ball and its complement touch; a third ball overlaps the complement",
       packing("-2 0 1", "1 2", ["0,1 0 0 0 1", "0,-1 0 0 0 -1", "0 0,1 0 0 1"]), reason="overlap", step=3, pair=[1, 2])
expect("a ball and its complement only: fewer than 3 balls", packing("-2 0 1", "1 2", ["0,1 0 0 0 1", "0,-1 0 0 0 -1"]),
       reason="fewer than 3 balls", balls=2, contacts=1)
# a ball of negative fifth coordinate that is a legitimate member: the complement of a small ball around -e_4 holds
# nothing else, so use three balls: the large ball B = complement of the 45-degree ball at e_1, and two small balls
# inside that 45-degree ball?  They would lie outside B's interior: v = (-alpha e_1, -1) and balls near e_1.
inner = ["0,-1 0 0 0 -1", "5/3 0 0 0 4/3", "0,1 0 0 0 1"]
expect("a large ball (negative fifth coordinate) and a ball in its complement: valid, but two more overlap",
       packing("-2 0 1", "1 2", inner), reason="overlap", step=3, pair=[1, 2])
expect("a large ball and one small ball in its complement, plus one touching from inside",
       packing("-2 0 1", "1 2", ["0,-1 0 0 0 -1", "5/3 0 0 0 4/3"]), reason="fewer than 3 balls", balls=2, contacts=0)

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
                   reason="no improvement", balls=3, contacts=2)
        else:
            expect("overlap of about 2^-%d (numbers of %d bits)" % (bits + 1, bits), packing("-2 0 1", "1 2", b),
                   reason="overlap", step=3, pair=[0, 1])
        # the same over (x^2-2)(x-3), with t + lambda (x^2-2), lambda = (3q - P)/7: the gcd is x - 3, no root in [1,2]
        lam = "%d/7" % (3 * q1 - P1)
        b2 = ["1 0 0 0 0", "%d/7,%d,%d/7 1 0 0 %d/7,%d,%s" % (-(7 * (P1 + 1) - 2 * (3 * q1 - P1)), q1, -(3 * q1 - P1),
                                                              7 * (P1 + 1) - 2 * (3 * q1 - P1), -q1, lam), "-1 -1 0 0 1"]
        if sign == 1:
            expect("the same gap over the reducible polynomial (x^2-2)(x-3)", packing("6 -2 -3 1", "1 2", b2),
                   reason="no improvement", balls=3, contacts=2)
        else:
            expect("the same overlap over the reducible polynomial (x^2-2)(x-3)", packing("6 -2 -3 1", "1 2", b2),
                   reason="overlap", step=3, pair=[0, 1])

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
       balls=120, contacts=720, pairs=7140, value=2 * 720 * 607 - 120 * 7656)
expect("600-cell against the record 11.99: accepted", packing("5 0 -5 0 1", "3/2 2", C600), "accepted",
       rec=record(record_numerator=1199, record_denominator=100), balls=120, contacts=720, average="12/1")
# the conjugate vectors are unit vectors too, but with negative fifth coordinate (balls larger than a hemisphere)
expect("600-cell with the other positive root of the polynomial: the conjugate balls overlap",
       packing("5 0 -5 0 1", "1 3/2", C600), reason="v5 + w5 < 0", step=3)
one_off = list(C600)
t = one_off[17].split(" ")
t[4] = "0,-2,0,2"
one_off[17] = " ".join(t)
expect("600-cell, one coefficient changed by 1", packing("5 0 -5 0 1", "3/2 2", one_off), reason="<v,v> is not 1",
       step=2, ball=17)
expect("600-cell, one ball twice", packing("5 0 -5 0 1", "3/2 2", C600 + [C600[100]]), reason="overlap", step=3,
       pair=[100, 120])
expect("600-cell without one ball: 119 balls, 708 pairs", packing("5 0 -5 0 1", "3/2 2", C600[1:]),
       reason="no improvement", balls=119, contacts=708)
# the same balls over the generator 10^9 theta: coefficients r_k / 10^(9k), far too large for 64-bit products


def scaled(ball):
    out = []
    for c in ball.split(" "):
        out.append(",".join(x if (k == 0 or x == "0") else "%s/1%s" % (x, "0" * (9 * k)) for k, x in enumerate(c.split(","))))
    return " ".join(out)


BIG = packing("5%s 0 -5%s 0 1" % ("0" * 36, "0" * 18), "15%s 2%s" % ("0" * 8, "0" * 9), [scaled(b) for b in C600])
expect("600-cell over the generator 10^9 theta (numbers too large for 64 bits): exact rationals", BIG,
       reason="no improvement", balls=120, contacts=720, arithmetic="exact rationals")

# the same balls over the generator 3 theta (x^4 - 45x^2 + 405): larger integers, still within 64 bits


def over(scale, ball):
    out = []
    for c in ball.split(" "):
        out.append(",".join(x if (k == 0 or x == "0") else "%s/%d" % (x, scale ** k) for k, x in enumerate(c.split(","))))
    return " ".join(out)


expect("600-cell over the generator 3 theta", packing("405 0 -45 0 1", "9/2 6", [over(3, b) for b in C600]),
       reason="no improvement", balls=120, contacts=720)
expect("600-cell over the generator theta/2 (non-monic polynomial 16x^4 - 20x^2 + 5)",
       packing("5 0 -20 0 16", "3/4 1", [" ".join(",".join(str(int(x) * 2 ** k) for k, x in enumerate(c.split(",")))
                                                  for c in b.split(" ")) for b in C600]),
       reason="no improvement", balls=120, contacts=720)
# six balls that miss b0 = (1,0,0,0,0) by 2^-25: the 64-bit bounds cannot decide these pairs. Two of the six that
# use different coordinates overlap, (1, 3) first
P, q = pell(24)
if P * P - 2 * q * q != 1:
    P, q = P + 2 * q, P + q
T6 = ["1 0 0 0 0"] + ["%d,%d %s %d,%d" % (-(P + 1), q, mid, P + 1, -q)
                      for mid in ("1 0 0", "-1 0 0", "0 1 0", "0 -1 0", "0 0 1", "0 0 -1")]
expect("six balls at 2^-25 from a seventh, and an overlap among them", packing("-2 0 1", "1 2", T6), reason="overlap",
       step=3, pair=[1, 3])
if HAVE_NUMPY:
    expect("the same with a limit of 5 pairs for the exact routine", packing("-2 0 1", "1 2", T6),
           reason="too many pairs", rec=record(limits={"max_exact_pairs": 5}))
    expect("the same with a limit of 6 pairs", packing("-2 0 1", "1 2", T6), reason="overlap", step=3, pair=[1, 3],
           rec=record(limits={"max_exact_pairs": 6}))
expect("a common denominator above the limit of the record", packing("-2 0 1", "1 2", C16[:7] + ["0 0 0 0,-1/3 1"]),
       reason="least common denominator", rec=record(limits={"max_denominator_bits": 1}))

# --- malformed files ----------------------------------------------------------------------------------------------------
GOOD = packing("-2 0 1", "1 2", C16)
for name, text, why in (
        ("no poly line", GOOD.replace("poly", "polynomial"), "first data line"),
        ("constant polynomial", GOOD.replace("poly -2 0 1", "poly 5"), "first data line"),
        ("leading coefficient 0", GOOD.replace("poly -2 0 1", "poly -2 0 1 0"), "leading coefficient"),
        ("degree above the limit", GOOD.replace("poly -2 0 1", "poly -2 0 1 0 0 0 0 0 0 1"), "degree 9"),
        ("interval with one number", GOOD.replace("interval 1 2", "interval 1"), "second data line"),
        ("interval with lo = hi", GOOD.replace("interval 1 2", "interval 2 2"), "lo < hi"),
        ("interval reversed", GOOD.replace("interval 1 2", "interval 2 1"), "lo < hi"),
        ("n missing", GOOD.replace("n 8\n", ""), "third data line"),
        ("n too small for the lines", GOOD.replace("n 8", "n 7"), "announces 7 balls and has 8"),
        ("n too large for the lines", GOOD.replace("n 8", "n 9"), "announces 9 balls and has 8"),
        ("n = 0", "poly -2 0 1\ninterval 1 2\nn 0\n", "0 balls"),
        ("n above the limit", GOOD.replace("n 8", "n 60001"), "60001 balls"),
        ("four coordinates", GOOD.replace("0,1 0 0 0 1", "0,1 0 0 1"), "five coordinates"),
        ("six coordinates", GOOD.replace("0,1 0 0 0 1", "0,1 0 0 0 0 1"), "five coordinates"),
        ("three coefficients for degree 2", GOOD.replace("0,1 0 0 0 1", "0,1,0 0 0 0 1"), "more than 2 coefficients"),
        ("empty coefficient", GOOD.replace("0,1 0 0 0 1", "0,,1 0 0 0 1"), "more than 2 coefficients"),
        ("trailing comma", GOOD.replace("0,1 0 0 0 1", "0, 0 0 0 1"), "not a plain integer"),
        ("plus sign", GOOD.replace("0,1 0 0 0 1", "0,+1 0 0 0 1"), "not a plain integer"),
        ("leading zero", GOOD.replace("0,1 0 0 0 1", "0,01 0 0 0 1"), "not a plain integer"),
        ("minus zero", GOOD.replace("0,1 0 0 0 1", "-0,1 0 0 0 1"), "not a plain integer"),
        ("decimal point", GOOD.replace("0,1 0 0 0 1", "0,1.0 0 0 0 1"), "not a plain integer"),
        ("exponent", GOOD.replace("0,1 0 0 0 1", "0,1e0 0 0 0 1"), "not a plain integer"),
        ("denominator 0", GOOD.replace("0,1 0 0 0 1", "0,1/0 0 0 0 1"), "denominator 0"),
        ("negative denominator", GOOD.replace("0,1 0 0 0 1", "0,1/-1 0 0 0 1"), "without sign"),
        ("two slashes", GOOD.replace("0,1 0 0 0 1", "0,1/1/1 0 0 0 1"), "not a plain integer"),
        ("41 digits", GOOD.replace("0,1 0 0 0 1", "0,1 0 0 0 %s/%s" % ("1" * 41, "1" * 41)), "at most 40 digits"),
        ("a letter", GOOD.replace("0,1 0 0 0 1", "0,x 0 0 0 1"), "not a plain integer"),
        ("empty file", "", "empty file"),
        ("comments only", "# nothing\n\n# here\n", "no data line"),
        ("a byte above 0x7E", GOOD.encode("ascii") + b"# caf\xe9\n", "only printable ASCII"),
        ("a NUL byte", GOOD.encode("ascii") + b"\x00\n", "only printable ASCII"),
        ("a lone CR", GOOD.replace("\n", "\r"), "only printable ASCII"),
        ("a line of 5000 characters", GOOD + "# " + "x" * 5000 + "\n", "longer than 4096"),
):
    expect("malformed: " + name, text, reason=why)
expect("file above the size limit", GOOD + "# padding\n" * 300, reason="file too large",
       rec=record(limits={"max_bytes": 2000}))
expect("more lines than the limit", GOOD, reason="more than 5 lines", rec=record(limits={"max_lines": 5}))
expect("a directory instead of a file", None, reason="", path=TMP)
expect("a missing file", None, reason="cannot be opened", path=os.path.join(TMP, "no-such-file"))
expect("a record for another program", GOOD, "error", reason="is for program", rec=record(program="words"))
expect("a record whose fraction is not two integers", GOOD, "error", reason="record needs integers",
       rec=record(record_numerator=11.9, record_denominator=1))
expect("large numbers and more balls than the slow path admits", BIG,
       reason="numbers too large" if HAVE_NUMPY else "numpy is needed", verdict="refused" if HAVE_NUMPY else "error",
       rec=record(limits={"max_slow_work": 100000}))

# --- the answer of evidence/ ----------------------------------------------------------------------------------------------
if os.path.exists(ANSWER) and HAVE_NUMPY:
    expect("the 25,599-ball packing of evidence/: accepted", None, "accepted", path=ANSWER, balls=25599,
           contacts=161439, value=1002, average="107626/8533", pairs=327641601)
    with open(ANSWER, encoding="ascii") as f:
        lines = f.read().split("\n")
    lines[2000] = lines[2000][:-1] + ("7" if lines[2000][-1] != "7" else "8")
    expect("the same with one digit changed", "\n".join(lines), reason="<v,v> is not 1", step=2, ball=1997)
    del lines[2000]
    lines[2] = "n 25598"
    expect("the same with one ball left out: still a packing, below the record", "\n".join(lines),
           reason="no improvement", balls=25598)
    expect("the answer with 1 s of CPU: a clean refusal", None, reason="time limit", path=ANSWER,
           rec=record(limits={"cpu_seconds": 1}))
    if sys.platform.startswith("linux"):           # where the address-space limit can be set
        expect("the answer with 16 MB of memory: a clean refusal", None, reason="memory limit", path=ANSWER,
               rec=record(limits={"memory_mb": 16}))
    else:
        print("skip  the memory limit (it cannot be set on this platform)")
else:
    print("skip  the answer of evidence/ (%s)" % ("numpy is not installed" if os.path.exists(ANSWER) else "not in this checkout"))

shutil.rmtree(TMP, ignore_errors=True)
print("%d checks, %d failed%s" % (COUNT[0], len(FAILED), "" if not FAILED else ": " + "; ".join(FAILED)))
sys.exit(1 if FAILED else 0)
