"""Finite ball packings on the 3-sphere, given by vectors with coordinates in a real number field.

    python3 -I ball_packing.py records/<problem id>.json <answer file>

Prints exactly one line of JSON, the verdict, in the form used by the computer-science checkers (tools/cs/_common.py):
    {"problem": ..., "verdict": "accepted" | "refused", "reason": ..., "value": ..., "balls": n, "contacts": E, ...}
A refusal also says what kind of refusal it is, in "refusal": "limit" (a limit of this checker was reached, which
says nothing about the packing), "format" (the file is not in the required format), "geometry" (the file is well
formed but does not describe a packing as required) or "value" (a packing whose value is not above the record).
Exit status: 0 accepted, 1 refused, 2 the record (ours) is unusable, the limits cannot be set (Linux), or the checker
itself failed.

The answer file is only read, never run. It must be a regular file of printable ASCII (space, tab, LF; CRLF is read
as LF); lines starting with '#' and empty lines are ignored. Its data lines are

    poly c0 c1 ... cd        integer coefficients of a polynomial f, lowest degree first (d >= 1, cd != 0)
    interval lo hi           two rationals lo < hi: [lo, hi] contains exactly one real root of f, called alpha
    n N                      the number of balls
    N lines, one ball each:  five coordinates separated by blanks; a coordinate is r0,r1,...,rk (k < d), which
                             means r0 + r1 alpha + ... + rk alpha^k; each r is an integer or a fraction p/q

A ball on S^3 with centre u and angular radius r in (0, pi) is the vector v = (u, cos r)/sin r of R^5, and
<v,w> = v1 w1 + v2 w2 + v3 w3 + v4 w4 - v5 w5. What is tested, in this order:

 (1) [lo, hi] contains exactly one real root of f (Sturm sequence of the squarefree part of f);
 (2) <v,v> = 1 for every ball;
 (3) v5 + w5 >= 0 and <v,w> <= -1 for every pair of balls (their interiors are disjoint); E is the number of pairs
     with <v,w> = -1 (the balls touch);
 (4) n >= 3 and 2E/n is strictly above the record of the record file (a fraction "record_numerator" /
     "record_denominator"): the integer "value" = 2E * denominator - n * numerator must be positive.

Every decision is made with integers and fractions; there is no floating-point number in this program. An element
of Q(alpha) is a polynomial in alpha reduced modulo a polynomial m that vanishes at alpha. Its sign is found by
  - an exact zero test: the reduced polynomial is zero, or its gcd with m vanishes at alpha (a Sturm count; this is
    needed when f is reducible, and m is then replaced by the factor that vanishes at alpha);
  - otherwise interval arithmetic with rational end points on an isolating interval of alpha, which is bisected
    until the interval for the value excludes 0.
For the pairs there are two ways. Without numpy, or when the numbers of the file are too large for 64 bits, every
pair is treated with Python integers and the exact routine above; this is allowed while (number of pairs) times
(degree of m)^2 is at most "max_slow_work", and a larger file is then refused at once (or, without numpy, the
verdict is "error"). Otherwise numpy
computes the reduced polynomials of <v,w> + 1 for whole blocks of pairs in 64-bit integers, and decides the sign of
most of them by one step of the same interval arithmetic with integer end points. A bound computed beforehand with
Python integers from the largest numbers of the file ("maxC" below 2^62) proves that no 64-bit operation of these
products can overflow, and the precision of the integer end points is chosen for each block from the largest
numbers that actually occur in it, so that the same holds for the sign step. Whatever the integer bounds do not
decide goes to the exact routine above; if that happens for more than "max_exact_pairs" pairs the file is refused.

Limits (all in the record): size of the file, length and number of lines, number of balls, degree of f, digits of
each integer, bits of the least common denominator of all coordinates, CPU time, wall time, address space.
"""
import hashlib
import json
import os
import signal
import stat
import sys
from fractions import Fraction
from math import gcd

try:
    import resource
except ImportError:                      # not on this platform: the time limit is then the alarm only
    resource = None
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")       # numpy's linear-algebra threads are not used here (integers only)
try:
    import numpy as np
except ImportError:
    np = None

PROGRAM = "ball_packing"
VERSION = "2"
INT64_SAFE = 1 << 62                     # every 64-bit intermediate value is proved to stay below this
MAX_BISECTIONS = 100000
# On Linux both limits can be set, so a limit that is not in force after we set it is a fault of the runner and the
# run ends as an error. Elsewhere the program runs with what it got (macOS does not let the address space be limited).
STRICT_LIMITS = sys.platform.startswith("linux")
REFUSALS = ("limit", "format", "geometry", "value")


class Refuse(Exception):
    """The answer is refused. `kind` is the field "refusal" of the verdict:
      "limit"     a limit of this checker was reached (size, digits, degree, time, memory, the budgets for exact
                  work, ...): this says nothing about the packing;
      "format"    the file is not in the required format;
      "geometry"  the file is well formed but does not describe a packing as required (steps 1 to 3, n < 3);
      "value"     a valid packing whose value is not above the record (returned by check(), never raised).
    `reason` says why, `details` are added to the verdict."""

    def __init__(self, kind, reason, **details):
        if kind not in REFUSALS:                 # a bug of ours; it ends as a checker error, never as a refusal
            raise ValueError("unknown kind of refusal %r" % (kind,))
        super().__init__(reason)
        self.kind = kind
        self.reason = reason
        self.details = details


class Unusable(Exception):
    """Not the contributor's fault: the record, the machine (no numpy for a large file) or this program."""


class _Timeout(Exception):
    pass


def _on_timeout(signum, frame):
    raise _Timeout()


def short(text, n=40):
    text = str(text)
    return json.dumps(text if len(text) <= n else text[:n] + "...")


# --- reading the file (as tools/cs/_common.py read_lines) -----------------------------------------------------------

def read_lines(path, max_bytes, max_line, max_lines):
    """([(line number, stripped text)], sha256 of the bytes read): comments and blank lines left out."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags)
    except OSError as e:                         # (the answer must be a readable regular file, not a link)
        raise Refuse("format", "the answer file cannot be opened (missing, a link, or not readable): %s" % e.strerror)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise Refuse("format", "the answer is not a regular file")
        if st.st_size > max_bytes:
            raise Refuse("limit", "file too large: %d bytes, limit %d" % (st.st_size, max_bytes))
        chunks, total = [], 0
        while total <= max_bytes:
            b = os.read(fd, min(1 << 20, max_bytes + 1 - total))
            if not b:
                break
            chunks.append(b)
            total += len(b)
    finally:
        os.close(fd)
    data = b"".join(chunks)
    digest = hashlib.sha256(data).hexdigest()
    if len(data) > max_bytes:
        raise Refuse("limit", "file too large: more than %d bytes" % max_bytes)
    if not data.strip():
        raise Refuse("format", "empty file")
    data = data.replace(b"\r\n", b"\n")
    bad = data.translate(None, bytes(range(0x20, 0x7F)) + b"\n\t")
    if bad:
        off = data.index(bad[:1])
        raise Refuse("format", "byte 0x%02x at offset %d: only printable ASCII, tab and line feed are allowed"
                     % (bad[0], off))
    out = []
    for no, line in enumerate(data.decode("ascii").split("\n"), 1):
        if len(line) > max_line:
            raise Refuse("limit", "line %d is longer than %d characters" % (no, max_line))
        line = line.strip(" \t")
        if not line or line.startswith("#"):
            continue
        out.append((no, line))
        if len(out) > max_lines:
            raise Refuse("limit", "more than %d lines" % max_lines)
    if not out:
        raise Refuse("format", "no data line in the file")
    return out, digest


def parse_int(tok, no, what, max_digits):
    """A plain decimal integer: optional '-', no '+', no leading zeros, no '-0', at most max_digits digits."""
    neg = tok.startswith("-")
    digits = tok[1:] if neg else tok
    if not digits or not (digits.isascii() and digits.isdigit()) \
            or (len(digits) > 1 and digits[0] == "0") or (neg and digits == "0"):
        raise Refuse("format", "line %d: %s %s is not a plain integer" % (no, what, short(tok)))
    if len(digits) > max_digits:                 # a well-formed integer, longer than our limit
        raise Refuse("limit", "line %d: %s %s has %d digits, at most %d digits are allowed"
                     % (no, what, short(tok), len(digits), max_digits))
    return int(tok)


def parse_rat(tok, no, what, max_digits):
    """(numerator, denominator > 0) of 'p' or 'p/q' (not necessarily in lowest terms)."""
    if "/" in tok:
        p, _, q = tok.partition("/")
        num = parse_int(p, no, what, max_digits)
        if q.startswith("-"):
            raise Refuse("format", "line %d: %s %s: a denominator is written without sign" % (no, what, short(tok)))
        den = parse_int(q, no, what, max_digits)
        if den == 0:
            raise Refuse("format", "line %d: %s %s has denominator 0" % (no, what, short(tok)))
        return num, den
    return parse_int(tok, no, what, max_digits), 1


def read_packing(lines, lim):
    """(f: integer coefficients, lo, hi: Fractions, balls: [[5 lists of integers]], D: their common denominator)."""
    digits = min(int(lim["max_digits"]), 4000)        # (Python itself refuses to convert longer numbers)
    no, line = lines[0]
    t = line.split()
    if t[0] != "poly" or len(t) < 3:
        raise Refuse("format", "line %d: the first data line must be 'poly c0 c1 ... cd' with d >= 1" % no)
    f = [parse_int(x, no, "coefficient", digits) for x in t[1:]]
    d = len(f) - 1
    if f[-1] == 0:                               # (before the degree: trailing zeros do not make a degree)
        raise Refuse("format", "line %d: the leading coefficient (the last one) is 0" % no)
    if d > int(lim["max_degree"]):
        raise Refuse("limit", "line %d: degree %d, the limit is %d" % (no, d, int(lim["max_degree"])))
    if len(lines) < 3:
        raise Refuse("format", "the file must have the lines 'poly', 'interval' and 'n'")
    no, line = lines[1]
    t = line.split()
    if t[0] != "interval" or len(t) != 3:
        raise Refuse("format", "line %d: the second data line must be 'interval lo hi'" % no)
    lo = Fraction(*parse_rat(t[1], no, "end point", digits))
    hi = Fraction(*parse_rat(t[2], no, "end point", digits))
    if not lo < hi:
        raise Refuse("format", "line %d: the interval must have lo < hi" % no)
    no, line = lines[2]
    t = line.split()
    if t[0] != "n" or len(t) != 2:
        raise Refuse("format", "line %d: the third data line must be 'n N'" % no)
    n = parse_int(t[1], no, "number of balls", 9)
    if n < 1 or n > int(lim["max_balls"]):
        # more than the limit: ours; 0: too few balls for a packing (as 1 or 2 at step 4); negative: not a count
        kind = "limit" if n > 0 else "geometry" if n == 0 else "format"
        raise Refuse(kind, "line %d: %d balls; between 1 and %d are allowed" % (no, n, int(lim["max_balls"])))
    if len(lines) - 3 != n:
        raise Refuse("format", "the file announces %d balls and has %d ball lines" % (n, len(lines) - 3))
    raw = []
    D = 1
    dbits = int(lim.get("max_denominator_bits", 256))
    for no, line in lines[3:]:
        t = line.split()
        if len(t) != 5:
            raise Refuse("format", "line %d: a ball is five coordinates separated by blanks, found %d" % (no, len(t)))
        ball = []
        for c in t:
            parts = c.split(",")
            if len(parts) > d:
                raise Refuse("format", "line %d: coordinate %s has more than %d coefficients" % (no, short(c), d))
            co = []
            for x in parts:
                num, den = parse_rat(x, no, "coefficient", digits)
                if den != 1:
                    g = gcd(num, den)
                    num, den = num // g, den // g
                    if D % den:
                        D = D // gcd(D, den) * den
                        if D.bit_length() > dbits:
                            raise Refuse("limit", "line %d: the least common denominator of the coordinates has "
                                         "more than %d bits" % (no, dbits))
                co.append((num, den))
            ball.append(co)
        raw.append(ball)
    balls = [[[num * (D // den) for num, den in co] + [0] * (d - len(co)) for co in ball] for ball in raw]
    return f, lo, hi, balls, D


# --- polynomials with rational coefficients: lists, lowest degree first, no trailing zero ([] is 0) --------------------

def p_trim(p):
    while p and p[-1] == 0:
        p.pop()
    return p


def p_divmod(a, b):
    a, q = list(a), [Fraction(0)] * max(0, len(a) - len(b) + 1)
    while len(a) >= len(b):
        c = a[-1] / b[-1]
        k = len(a) - len(b)
        q[k] = c
        for i, x in enumerate(b):
            a[i + k] -= c * x
        a.pop()                                   # the leading term is now exactly 0
        p_trim(a)
    return p_trim(q), a


def p_gcd(a, b):
    """Monic gcd ([] if both are 0)."""
    a, b = list(a), list(b)
    while b:
        a, b = b, p_divmod(a, b)[1]
    return [x / a[-1] for x in a] if a else []


def p_eval(p, x):
    v = Fraction(0)
    for c in reversed(p):
        v = v * x + c
    return v


def sgn(x):
    return (x > 0) - (x < 0)


def roots_between(p, a, b):
    """Number of distinct real roots of p in the open interval (a, b); p squarefree, p(a) != 0, p(b) != 0."""
    chain = [list(p), p_trim([k * c for k, c in enumerate(p)][1:])]
    while chain[-1]:
        chain.append([-x for x in p_divmod(chain[-2], chain[-1])[1]])
    chain.pop()

    def variations(x):
        s = [sgn(p_eval(q, x)) for q in chain]
        s = [v for v in s if v]
        return sum(1 for u, v in zip(s, s[1:]) if u != v)
    return variations(a) - variations(b)


def interval_value(p, a, b):
    """(low, high) with low <= p(x) <= high for all a <= x <= b (Horner's scheme on intervals, exact end points)."""
    low = high = Fraction(0)
    for c in reversed(p):
        prods = (low * a, low * b, high * a, high * b)
        low, high = min(prods) + c, max(prods) + c
    return low, high


class Alpha:
    """The real number alpha. m is a squarefree polynomial with m(alpha) = 0. Either alpha is known to be the
    rational number `rational` (and m = x - alpha), or alpha is the only root of m in [a, b], m(a) m(b) < 0."""

    def __init__(self, f, lo, hi):
        f = [Fraction(c) for c in f]
        g = p_divmod(f, p_gcd(f, p_trim([k * c for k, c in enumerate(f)][1:])))[0]     # squarefree part
        ends = []
        for e in (lo, hi):
            if p_eval(g, e) == 0:
                ends.append(e)
                g = p_divmod(g, [-e, Fraction(1)])[0]
        inner = roots_between(g, lo, hi) if len(g) > 1 else 0
        if len(ends) + inner != 1:               # (well formed, but the numbers do not define alpha: step 1)
            raise Refuse("geometry", "the interval contains %d real roots of the polynomial; exactly one is required"
                         % (len(ends) + inner), step=1)
        self.version = 0
        self.rational = None
        self.a, self.b = lo, hi
        if ends:
            self._set_rational(ends[0])
        else:
            self._set_m(g)

    def _set_m(self, m):
        if len(m) == 2:
            self._set_rational(-m[0] / m[1])
            return
        self.m = [c / m[-1] for c in m]
        self.sa = sgn(p_eval(self.m, self.a))
        if self.sa == 0 or self.sa == sgn(p_eval(self.m, self.b)):
            raise Unusable("lost the isolating interval")
        self.version += 1

    def _set_rational(self, x):
        self.rational = x
        self.m = [-x, Fraction(1)]
        self.a = self.b = x
        self.version += 1

    def bisect(self):
        mid = (self.a + self.b) / 2
        s = sgn(p_eval(self.m, mid))
        if s == 0:
            self._set_rational(mid)
        elif s == self.sa:
            self.a = mid
        else:
            self.b = mid

    def narrow(self, bits):
        """Make the isolating interval shorter than 2^-bits."""
        while self.rational is None and (self.b - self.a) * (1 << bits) >= 1:
            self.bisect()

    def sign(self, p):
        """The sign of p(alpha), exactly; p is a list of rationals."""
        r = p_divmod(p_trim([Fraction(c) for c in p]), self.m)[1]
        if not r:
            return 0
        if self.rational is None:
            low, high = interval_value(r, self.a, self.b)
            if low > 0:
                return 1
            if high < 0:
                return -1
            g = p_gcd(r, self.m)                  # not decided at once: is r(alpha) = 0?
            if len(g) > 1:                        # m is reducible: one of g, m/g vanishes at alpha
                if roots_between(g, self.a, self.b) == 1:
                    self._set_m(g)
                    return 0
                self._set_m(p_divmod(self.m, g)[0])
                r = p_divmod(r, self.m)[1]        # coprime to the new m, so r(alpha) != 0
        for _ in range(MAX_BISECTIONS):
            if self.rational is not None:
                return sgn(p_eval(r, self.rational))
            low, high = interval_value(r, self.a, self.b)
            if low > 0:
                return 1
            if high < 0:
                return -1
            self.bisect()
        raise Unusable("a sign was not decided after %d bisections" % MAX_BISECTIONS)


# --- the packing -------------------------------------------------------------------------------------------------------

EPS = (1, 1, 1, 1, -1)


class Tables:
    """Everything that depends on the polynomial m in use: the coordinates reduced modulo m as integers Z over the
    common denominator D, and integers RT[t][k] with x^t = (1/TL) sum_k RT[t][k] x^k modulo m (t <= 2 dm - 2).
    Then  D^2 TL <v,w> = sum_c EPS[c] sum_{a,b} Z[v][c][a] Z[w][c][b] RT[a+b][k]  as a polynomial in alpha."""

    def __init__(self, alpha, balls, D0, d):
        self.version = alpha.version
        m = alpha.m
        dm = self.dm = len(m) - 1
        if dm == d:
            self.Z, self.D = balls, D0
        else:                                      # m is a proper factor of f: reduce the coordinates
            red, D = [], 1
            for ball in balls:
                rb = []
                for co in ball:
                    r = p_divmod(p_trim([Fraction(x, D0) for x in co]), m)[1]
                    for x in r:
                        if D % x.denominator:
                            D = D // gcd(D, x.denominator) * x.denominator
                    rb.append(r)
                red.append(rb)
            self.Z = [[[int(x * D) for x in r] + [0] * (dm - len(r)) for r in rb] for rb in red]
            self.D = D
        pw, cur = [], [Fraction(1)]
        for t in range(2 * dm - 1):
            pw.append(cur + [Fraction(0)] * (dm - len(cur)))
            cur = p_divmod([Fraction(0)] + cur, m)[1]
        TL = 1
        for row in pw:
            for x in row:
                TL = TL // gcd(TL, x.denominator) * x.denominator
        self.RT = [[int(x * TL) for x in row] for row in pw]
        self.TL = TL
        self.one = self.D * self.D * TL            # the number 1 in the scale of the inner products
        # Bounds for the 64-bit way. zmax[c][a] = the largest |Z[.][c][a]|. For all balls v, w and every k:
        #   |sum_a Z[v][c][a] RT[a+b][k]| <= gmax = sum_a zmax[c][a] |RT[a+b][k]|                     (<= maxT)
        #   |coefficient k of D^2 TL <v,w>| <= sum_c sum_b gmax zmax[c][b]                            (<= maxC - one)
        # and the same holds for every partial sum of these sums.
        zmax = [[0] * dm for _ in range(5)]
        for ball in self.Z:
            for c in range(5):
                row, co = zmax[c], ball[c]
                for a in range(dm):
                    if co[a] > row[a]:
                        row[a] = co[a]
                    elif -co[a] > row[a]:
                        row[a] = -co[a]
        self.zmax = zmax
        self.maxT = self.maxC = 0
        for k in range(dm):
            total = 0
            for c in range(5):
                for bb in range(dm):
                    g = sum(zmax[c][a] * abs(self.RT[a + bb][k]) for a in range(dm))
                    self.maxT = max(self.maxT, g)
                    total += g * zmax[c][bb]
            self.maxC = max(self.maxC, total)
        self.maxC += self.one                      # bound for every coefficient of <v,w> + 1

    def inner(self, i, j, add):
        """Coefficients (integers) of D^2 TL (<v_i, v_j> + add) as a polynomial in alpha."""
        dm, RT = self.dm, self.RT
        out = [0] * dm
        for c in range(5):
            zi, zj = self.Z[i][c], self.Z[j][c]
            for a in range(dm):
                if zi[a]:
                    for bb in range(dm):
                        if zj[bb]:
                            w = EPS[c] * zi[a] * zj[bb]
                            row = RT[a + bb]
                            for k in range(dm):
                                out[k] += w * row[k]
        out[0] += add * self.one
        return out


def power_bounds(alpha, dm, K):
    """Integers L[k] <= alpha^k 2^K <= U[k] for k < dm, each pair at most 1 apart where possible."""
    alpha.narrow(K + 8 * dm + 16)
    L, U = [1 << K], [1 << K]
    lo = hi = Fraction(1)
    for k in range(1, dm):
        prods = (lo * alpha.a, lo * alpha.b, hi * alpha.a, hi * alpha.b)
        lo, hi = min(prods), max(prods)
        L.append((lo.numerator << K) // lo.denominator)
        U.append(-((-hi.numerator << K) // hi.denominator))
    return L, U


def record_fraction(rec):
    num, den = rec.get("record_numerator"), rec.get("record_denominator")
    if type(num) is not int or type(den) is not int or den <= 0:
        raise Unusable("the record needs integers record_numerator and record_denominator > 0")
    return num, den


def check(rec, lines):
    lim = rec["limits"]
    num, den = record_fraction(rec)
    f, lo, hi, balls, D0 = read_packing(lines, lim)
    d, n = len(f) - 1, len(balls)
    alpha = Alpha(f, lo, hi)                                                      # (1)
    state = {"exact": 0}

    def exact_sign(coeffs):
        state["exact"] += 1
        return alpha.sign(coeffs)

    T = Tables(alpha, balls, D0, d)
    slow_work = int(lim.get("max_slow_work", 16000000))

    def slow_ok(tables):
        """The plain-Python way is admitted while its work, pairs times (degree of m)^2, is within the limit."""
        return n * (n - 1) // 2 * tables.dm ** 2 <= slow_work
    budget = {"left": int(lim.get("max_exact_pairs", 1000000)), "bits": None, "shift": 0}

    def too_large():
        if np is None:
            return Unusable("numpy is needed for a file of %d balls" % n)
        return Refuse("limit",                   # the cap on the numbers for the 64-bit way: not a geometric failure
                      "numbers too large for a file of %d balls: the bound for the coefficients of <v,w> + 1 has %d "
                      "bits, and a file of this size is checked only when it is below 2^62. Write the number field "
                      "with a generator whose polynomial has small coefficients, and the coordinates with small "
                      "numerators and denominators" % (n, T.maxC.bit_length()),
                      coefficient_bound_bits=T.maxC.bit_length())

    if not slow_ok(T) and not (np is not None and T.maxC < INT64_SAFE):
        raise too_large()

    # (2) <v,v> = 1
    for i in range(n):
        c = T.inner(i, i, -1)
        if any(c) and exact_sign(c) != 0:
            raise Refuse("geometry", "ball %d (line %d): <v,v> is not 1" % (i, lines[3 + i][0]), step=2, ball=i)
        if T.version != alpha.version:
            T = Tables(alpha, balls, D0, d)

    # (3a) v5 + w5 >= 0 for every pair: only pairs with a ball of negative v5 can fail
    negative = [i for i in range(n) if any(T.Z[i][4]) and exact_sign(T.Z[i][4]) < 0]
    if T.version != alpha.version:
        T = Tables(alpha, balls, D0, d)
    if len(negative) >= 2:
        raise Refuse("geometry", "balls %d and %d: v5 + w5 < 0" % (negative[0], negative[1]), step=3,
                     pair=negative[:2])
    if negative:
        i = negative[0]
        for j in range(n):
            if j != i and exact_sign([x + y for x, y in zip(T.Z[i][4], T.Z[j][4])]) < 0:
                raise Refuse("geometry", "balls %d and %d: v5 + w5 < 0" % (min(i, j), max(i, j)), step=3,
                             pair=[min(i, j), max(i, j)])
        if T.version != alpha.version:
            T = Tables(alpha, balls, D0, d)

    # (3b) <v,w> <= -1 for every pair; E = number of pairs with equality
    E, i0, fastT, used_fast = 0, 0, None, False
    while i0 < n - 1:
        if T.version != alpha.version:             # the polynomial in use changed (f is reducible): new tables
            T, fastT = Tables(alpha, balls, D0, d), None
        if np is not None and T.maxC < INT64_SAFE:
            if fastT is None:
                fastT = FastTables(T, alpha)
            i1, e, bad = fastT.block(i0, n, exact_sign, budget)
            used_fast = True
        else:
            if not slow_ok(T):
                raise too_large()
            i1, e, bad = i0 + 1, 0, None
            for j in range(i0 + 1, n):
                c = T.inner(i0, j, 1)
                if any(c):
                    sg = exact_sign(c)
                    if sg > 0:
                        bad = (i0, j)
                        break
                    e += sg == 0
                else:
                    e += 1
        if bad is not None:
            raise Refuse("geometry", "balls %d and %d overlap: <v,w> > -1" % bad, step=3, pair=list(bad))
        E += e
        i0 = i1

    value = 2 * E * den - n * num                                                  # (4)
    avg = Fraction(2 * E, n)
    details = {"balls": n, "contacts": E, "average": "%d/%d" % (avg.numerator, avg.denominator),
               "pairs": n * (n - 1) // 2, "exact_sign_calls": state["exact"],
               "arithmetic": "64-bit integers (numpy) and exact rationals" if used_fast else "exact rationals"}
    if used_fast and budget["bits"] is not None:
        details["filter_bits"], details["filter_shift"] = budget["bits"], budget["shift"]
    if n < 3:                                    # (the balls could cover S^3: not a packing as required)
        return {"value": value, "improved": False, "refusal": "geometry", "details": details,
                "reason": "a packing, but with fewer than 3 balls (%d balls, %d touching pairs)" % (n, E)}
    if value > 0:
        return {"value": value, "improved": True, "details": details,
                "reason": "valid packing of %d balls with %d touching pairs; 2E/n = %d/%d is above %d/%d"
                          % (n, E, avg.numerator, avg.denominator, num, den)}
    return {"value": value, "improved": False, "refusal": "value", "details": details,
            "reason": "no improvement: valid packing of %d balls with %d touching pairs, but 2E/n = %d/%d is not "
                      "above %d/%d" % (n, E, avg.numerator, avg.denominator, num, den)}


class FastTables:
    """64-bit arrays for the pairs. All bounds below are computed with Python integers before any array operation."""

    def __init__(self, T, alpha):
        self.T = T
        dm, n = T.dm, len(T.Z)
        # only the coefficients (c, a) that are not 0 in every ball are used; for these every |Z| and every |RT|
        # that occurs below is at most maxC < 2^62
        keep = [(c, a) for c in range(5) for a in range(dm) if T.zmax[c][a]]
        Z = np.array([[ball[c][a] for c, a in keep] for ball in T.Z], dtype=np.int64).reshape(n, len(keep))
        self.Zt = np.ascontiguousarray(Z.T)
        self.G = []                                                    # G[k] = Z M_k
        for k in range(dm):
            Mk = np.array([[EPS[c] * T.RT[a + bb][k] if c == c2 else 0 for c2, bb in keep] for c, a in keep],
                          dtype=np.int64).reshape(len(keep), len(keep))
            Gk = Z @ Mk                                                # |entries| and partial sums <= maxT
            self.G.append(Gk if np.any(Gk != 0) else None)
        # |alpha^k| + 1 <= amax[k], from a first enclosure of alpha^k; later enclosures lie inside it
        low, high = power_bounds(alpha, dm, 0)
        self.amax = [max(abs(l), abs(u)) + 1 for l, u in zip(low, high)]
        self.alpha = alpha
        self.enclosures = {}
        self.rows = max(1, min(4096, (1 << 20) // n))                  # about 2^20 pairs at a time

    def precision(self, cmax):
        """(K, sh) for the sign step of a block whose coefficients satisfy |C[k]| <= cmax[k], or None when alpha is
        too large for a 64-bit sign step (the sum of amax[k] over the k with cmax[k] != 0 is above 2^61). The step
        uses integers L[k] <= alpha^k 2^K <= U[k], so |L[k]|, |U[k]| <= amax[k] 2^K, and adds products of these
        with the coefficients over k. With every sum below taken over the k with cmax[k] != 0:
          - sh = 0: the coefficients are used exactly, and  sum_k cmax[k] amax[k] 2^K <= 2^61,  with K the largest
            such K up to 60;
          - sh >= 1, only when even K = 0 breaks the bound above: K = 0, the coefficients are divided by 2^sh and
            rounded down and up (each of these is at most (cmax[k] >> sh) + 1 in absolute value), and
            sum_k ((cmax[k] >> sh) + 1) amax[k] <= 2^61,  with sh the smallest such shift.
        Either way every product and every partial sum of the products in block() stays at most 2^61 =
        INT64_SAFE / 2 in absolute value. (With sh = 0 the second sum is not bounded by 2^61: for cmax = [2] and
        amax = [2] the result is K = 59, and 3 * 2 * 2^59 > 2^61 while 2 * 2 * 2^59 = 2^61.)"""
        amax = [a for c, a in zip(cmax, self.amax) if c]          # (a coefficient that is 0 in the block is left out)
        cmax = [c for c in cmax if c]
        if sum(amax) > INT64_SAFE >> 1:
            return None                                           # alpha is too large for a 64-bit sign step
        w = sum(c * a for c, a in zip(cmax, amax))
        K = (INT64_SAFE // w).bit_length() - 2 if w else 60
        if K >= 0:
            return min(K, 60), 0
        sh = 1
        while sum(((c >> sh) + 1) * a for c, a in zip(cmax, amax)) > INT64_SAFE >> 1:
            sh += 1
        return 0, sh

    def block(self, i0, n, exact_sign, budget):
        """Rows i0 <= i < i1 against the columns j > i. Returns (i1, touching pairs, an overlapping pair or None):
        the first overlapping pair, or, when the budget for exact work would be passed, the first one that the 64-bit
        step has proven."""
        T, dm = self.T, self.T.dm
        i1 = min(n - 1, i0 + self.rows)
        C = []
        for k in range(dm):
            if self.G[k] is None:
                C.append(None)
            else:                                # entries and partial sums <= maxC - one (see Tables)
                C.append(self.G[k][i0:i1] @ self.Zt[:, i0 + 1:])
        shape = (i1 - i0, n - i0 - 1)
        if C[0] is None:
            C[0] = np.zeros(shape, dtype=np.int64)
        C[0] += T.one                            # <v,w> + 1; |entries| <= maxC
        pair = np.arange(shape[1])[None, :] >= np.arange(shape[0])[:, None]      # column j > row i
        zero = pair.copy()
        for k in range(dm):
            if C[k] is not None:
                zero &= C[k] == 0
        e = int(zero.sum())
        todo = pair & ~zero
        # the sign step: lower <= (sum_k C[k] alpha^k) 2^(K - sh) <= upper, in 64-bit integers
        cmax = [0 if C[k] is None else max(int(C[k].max()), -int(C[k].min())) for k in range(dm)]
        prec = self.precision(cmax)
        K, sh = prec if prec is not None else (0, 0)
        if K not in self.enclosures:
            self.enclosures[K] = power_bounds(self.alpha, dm, K)
        L, U = self.enclosures[K]
        if prec is not None and sum(((c >> sh) + 1) * max(abs(l), abs(u))
                                    for c, l, u in zip(cmax, L, U) if c) >= INT64_SAFE:
            raise Unusable("the 64-bit bound of the sign step does not hold")       # (excluded by precision())
        if prec is not None:
            budget["bits"] = K if budget["bits"] is None else min(budget["bits"], K)
            budget["shift"] = max(budget["shift"], sh)
        lower = np.zeros(shape, dtype=np.int64)
        upper = np.zeros(shape, dtype=np.int64)
        for k in range(dm):
            if prec is None or cmax[k] == 0:     # without a sign step lower = upper = 0: nothing is decided here
                continue
            if sh == 0:                          # C[k] in [C[k] L, C[k] U] or the reverse, by the sign of C[k]
                pos = C[k] >= 0
                lower += np.where(pos, C[k] * L[k], C[k] * U[k])
                upper += np.where(pos, C[k] * U[k], C[k] * L[k])
            else:                                # C[k] / 2^sh lies between its floor and its ceiling
                down = C[k] >> sh
                up = -((-C[k]) >> sh)
                prods = (down * L[k], down * U[k], up * L[k], up * U[k])
                lower += np.minimum(np.minimum(prods[0], prods[1]), np.minimum(prods[2], prods[3]))
                upper += np.maximum(np.maximum(prods[0], prods[1]), np.maximum(prods[2], prods[3]))
        positive = todo & (lower > 0)
        todo &= ~(positive | (upper < 0))
        bad = None
        rows, cols = np.nonzero(positive)
        if len(rows):
            bad = (i0 + int(rows[0]), i0 + 1 + int(cols[0]))             # np.nonzero is in row order
        rows, cols = np.nonzero(todo)
        if bad is not None:                      # only the pairs before the first overlap found so far matter
            before = (rows < bad[0] - i0) | ((rows == bad[0] - i0) & (cols < bad[1] - i0 - 1))
            rows, cols = rows[before], cols[before]
        budget["left"] -= len(rows)
        if budget["left"] < 0:                   # our budget for exact work: says nothing about the packing
            if bad is not None:                  # but an overlap is already proven: that is the verdict
                return i1, e, bad
            raise Refuse("limit",
                         "too many pairs are not decided by the 64-bit bounds and need the exact routine (the limit "
                         "was passed in the rows %d to %d): the integers of the file are too large for its number of "
                         "balls. Write the number field with a generator whose polynomial has small coefficients"
                         % (i0, i1 - 1))
        for r, q in zip(rows.tolist(), cols.tolist()):                   # what the integer bounds did not decide
            i, j = i0 + r, i0 + 1 + q
            s = exact_sign([0 if C[k] is None else int(C[k][r, q]) for k in range(dm)])
            if s > 0:
                bad = (i, j)
                break
            e += s == 0
        return i1, e, bad


def address_space():
    """Bytes of address space in use now (Linux), or None where this cannot be read."""
    try:
        with open("/proc/self/statm") as fh:
            return int(fh.read().split()[0]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return None


def _limit(x):
    """A value of getrlimit as a number, or None for no limit: RLIM_INFINITY, or a negative number, which is how
    Python before 3.14 shows a limit of 2^63 or more on Linux."""
    return None if x == resource.RLIM_INFINITY or x < 0 else x


def _tighter(x, y):
    """The tighter of two limits, None meaning no limit."""
    return y if x is None else x if y is None else min(x, y)


def lower_limit(what, soft, hard):
    """Lower the resource limit `what` to at most (soft, hard). Returns the soft limit in force afterwards, as
    getrlimit reads it (None for no limit, or when it cannot be read).

    A runner may start us with limits of its own. We may lower a hard limit but not raise it, so asking for (240, 245)
    under an inherited (242, 242) would fail as a whole and leave the soft limit at 242. So the inherited limits are
    never raised, and an inherited soft limit that is tighter than ours is kept:
        new hard = min(hard, inherited hard),   new soft = min(soft, inherited soft, new hard),
    and for the CPU time new soft <= new hard - 1 when the new hard limit is at least 2 s: Linux kills at the hard
    limit without first sending the signal of the soft limit (SIGXCPU), which the verdict needs, so an inherited
    (200, 200) becomes (199, 200), while (1, 1) is kept so that set-up itself is not interrupted. This is a request
    that lowers or keeps every value and is therefore allowed wherever the limit can be set at all."""
    try:
        old_soft, old_hard = (_limit(x) for x in resource.getrlimit(what))
        new_hard = _tighter(hard, old_hard)
        new_soft = _tighter(_tighter(soft, old_soft), new_hard)
        if what == resource.RLIMIT_CPU and new_hard is not None and new_hard >= 2:
            new_soft = min(new_soft, new_hard - 1)
        resource.setrlimit(what, (new_soft, new_hard))
    except (ValueError, OSError):        # a limit that this platform does not let us set (macOS: the address space)
        pass
    try:
        return _limit(resource.getrlimit(what)[0])
    except (ValueError, OSError):
        return None


def enforce_limit(name, what, soft, hard, unit):
    """lower_limit(what, soft, hard); with STRICT_LIMITS (Linux), a soft limit in force that is still above `soft`
    is a set-up error: the runner's fault, never the contributor's, so the verdict is "error" (Unusable)."""
    got = lower_limit(what, soft, hard)
    if STRICT_LIMITS and (got is None or got > soft):
        raise Unusable("set-up error: the %s limit cannot be enforced: asked for a soft limit of %d %s, the limit in "
                       "force is %s" % (name, soft, unit, "none" if got is None else "%d %s" % (got, unit)))
    return got


def main():
    out = {"checker": PROGRAM, "checker_version": VERSION}
    code = 2
    try:
        if len(sys.argv) != 3:
            raise SystemExit("usage: python3 -I %s.py <record.json> <answer file>" % PROGRAM)
        with open(sys.argv[1], encoding="utf-8") as fh:
            rec = json.load(fh)
        if rec.get("program") != PROGRAM:
            raise SystemExit("record %s is for program %r, not %r" % (sys.argv[1], rec.get("program"), PROGRAM))
        out["problem"] = rec["id"]
        out["record"] = "%d/%d" % record_fraction(rec)
        out["direction"] = "above"
        lim = rec["limits"]
        cpu, mem = int(lim["cpu_seconds"]), int(lim["memory_mb"])
        signal.signal(signal.SIGALRM, _on_timeout)
        signal.alarm(2 * cpu + 5)
        cpu_now, mem_now = cpu, mem                # the limits in force, for the reasons below
        base = address_space()                     # the interpreter and numpy, before any work on the file
        if resource is not None:
            signal.signal(signal.SIGXCPU, _on_timeout)
            got = enforce_limit("CPU time", resource.RLIMIT_CPU, cpu, cpu + 5, "s")
            if got is not None and got < cpu:      # the runner's tighter limit, kept
                cpu_now = got
            if base is None:
                # The memory limit is counted from what the interpreter and numpy occupy at start-up. On Linux that
                # is read from /proc; without it the runner is broken, and an absolute limit of `mem` MB would be
                # tighter than documented by that amount and could refuse a valid file. Elsewhere (no /proc) the
                # limit stays absolute, as before; macOS does not apply it at all.
                if STRICT_LIMITS:
                    raise Unusable("set-up error: the address space in use cannot be read (/proc/self/statm), so the "
                                   "memory limit of %d MB on top of it cannot be set" % mem)
                base = 0
            got = enforce_limit("address-space", resource.RLIMIT_AS, base + (mem << 20), base + ((mem + 256) << 20),
                                "bytes")
            if got is not None and got < base + (mem << 20):
                mem_now = max(0, got - base) >> 20
        try:
            lines, out["file_sha256"] = read_lines(sys.argv[2], int(lim["max_bytes"]), int(lim.get("max_line", 4096)),
                                                   int(lim.get("max_lines", 200000)))
            res = check(rec, lines)
            signal.alarm(0)
            out["value"] = res["value"]
            out.update(res.get("details", {}))
            out["reason"] = res["reason"]
            if res["improved"]:
                out["verdict"], code = "accepted", 0
            else:
                out["verdict"], out["refusal"], code = "refused", res["refusal"], 1
        except Refuse as e:
            out["verdict"], out["refusal"], code = "refused", e.kind, 1
            out["reason"] = e.reason
            out.update(e.details)
        except _Timeout:
            out["verdict"], out["refusal"], code = "refused", "limit", 1
            out["reason"] = "time limit (%d s of CPU, or %d s of wall time) reached" % (cpu_now, 2 * cpu + 5)
        except MemoryError:
            # Room for the verdict: the soft limit up to the hard limit in force, which is 256 MB above ours or the
            # runner's tighter one. Whatever fails here, the verdict below is still written.
            if resource is not None:
                try:
                    hard = resource.getrlimit(resource.RLIMIT_AS)[1]
                    resource.setrlimit(resource.RLIMIT_AS, (hard, hard))
                except Exception:
                    pass
            out["verdict"], out["refusal"], code = "refused", "limit", 1
            out["reason"] = "memory limit (%d MB) reached" % mem_now
        except RecursionError:
            out["verdict"], out["refusal"], code = "refused", "limit", 1
            out["reason"] = "structure too deep"
    except SystemExit as e:
        out["verdict"], out["reason"], code = "error", str(e), 2
    except Unusable as e:
        out["verdict"], out["reason"], code = "error", str(e), 2
    except Exception as e:      # our own fault (record or checker), never the contributor's
        out["verdict"], out["reason"], code = "error", "checker error: %s: %s" % (type(e).__name__, e), 2
    signal.alarm(0)
    sys.stdout.write(json.dumps(out, sort_keys=True, ensure_ascii=True) + "\n")
    sys.stdout.flush()
    os._exit(code)


if __name__ == "__main__":
    main()
