# Checker for ball-packing-average-coordination-above-12-6129

    python3 -I ball_packing.py records/ball-packing-average-coordination-above-12-6129.json <answer file>

Decides whether a file describes a finite packing of balls with more contacts per ball (2E/n, where E is the number
of touching pairs) than the record, as the problem's page asks: exact arithmetic in Q(alpha), no floating point. It
follows the computer-science checkers (`tools/cs/`): the contributor's file is read as data and never run, a fixed
record of ours gives the value to beat and the limits, and one line of JSON is printed.

    {"problem": "ball-packing-average-coordination-above-12-6129", "verdict": "accepted",
     "reason": "valid packing of 25599 balls with 161439 touching pairs; 2E/n = 107626/8533 is above 7656/607",
     "value": 1002, "balls": 25599, "contacts": 161439, "average": "107626/8533", "record": "7656/607",
     "direction": "above", "pairs": 327641601, "exact_sign_calls": 25599, "filter_bits": 36, "filter_shift": 0,
     "arithmetic": "64-bit integers (numpy) and exact rationals",
     "file_sha256": "...", "checker": "ball_packing", "checker_version": "1"}

- `verdict` is `accepted` (a valid packing, strictly above the record) or `refused`, with the `reason`: a rule that
  is broken (with `step` 1, 2 or 3 and a `ball` or `pair` that fails, numbered from 0; for step 3 it is a failing
  pair, not always the first one), or "no improvement" for a valid packing that only equals or trails the record.
  `value` is the integer `2*E*607 - n*7656` (for the record 7656/607): positive exactly when the packing is above
  the record. `average` is 2E/n in lowest terms.
- Exit status: 0 accepted, 1 refused, 2 our own error (a broken record, a missing numpy for a large file, or a bug).
- Python 3.10 or later. numpy is used when it is installed, and is needed for large files (more than about 1400
  balls for a field of degree 4).

## File format

Printable ASCII; lines that start with `#` and empty lines are ignored.

    poly 5 0 -5 0 1          integer coefficients of a polynomial f, lowest degree first: here x^4 - 5x^2 + 5
    interval 3/2 2           rationals lo < hi: [lo, hi] contains exactly one real root of f, called alpha
    n 25599                  the number of balls
    1,0,-1 -1 0 2,0,-1 0,-2,0,1          one ball per line: five coordinates separated by blanks

A coordinate `r0,r1,...,rk` (k below the degree of f) is the number r0 + r1 alpha + ... + rk alpha^k; each r is a
plain integer or a fraction `p/q` (no `+`, no leading zeros). The five coordinates are the vector
v = (u, cos r)/sin r of the ball on the sphere S^3 with centre u and angular radius r, as on the problem's page.
A stereographic projection from a point outside all the balls gives the packing in R^3.

## What is tested

With `<v,w> = v1 w1 + v2 w2 + v3 w3 + v4 w4 - v5 w5`, in this order:

1. `[lo, hi]` contains exactly one real root of f: a Sturm sequence of the squarefree part of f, with roots at the
   end points counted separately.
2. `<v,v> = 1` for every ball.
3. `v5 + w5 >= 0` and `<v,w> <= -1` for every pair of balls (disjoint interiors). E is the number of pairs with
   `<v,w> = -1` (touching balls). Every pair is examined.
4. n >= 3 and 2E/n strictly above the record. With three or more balls with pairwise disjoint interiors no two balls
   are complements of each other, so the balls do not cover S^3 and the projection to R^3 exists.

## How a sign is decided

An element of Q(alpha) is a polynomial in alpha, reduced modulo a polynomial m with m(alpha) = 0 (at first the
squarefree part of f). It is 0 when the reduced polynomial is 0, or when its gcd with m vanishes at alpha (a Sturm
count on the isolating interval; this happens only when f is reducible, and m is then replaced by the factor that
vanishes at alpha). Otherwise its sign is read from interval arithmetic with rational end points on the isolating
interval of alpha, which is bisected until the interval for the value excludes 0. f need not be monic, irreducible
or squarefree, and a root at an end of the interval, or a rational alpha, is handled.

For the pairs this would be too slow in Python alone (328 million pairs for the answer in `evidence/`), so there
are two ways:

- **Exact rationals only**, when numpy is missing or the numbers are too large for 64 bits (see the limits): every
  pair goes through the routine above. This is admitted while (number of pairs) x (degree of m)^2 is at most
  16,000,000 (`max_slow_work`): about 1400 balls for degree 4.
- **64-bit integers**: with numpy, the reduced polynomials of `<v,w> + 1` are computed for about a million pairs at a
  time. A pair whose polynomial is 0 touches. For the others one step of the same interval arithmetic with integer
  end points (`L[k] <= alpha^k 2^K <= U[k]`) gives the sign whenever its interval excludes 0, and what it leaves
  undecided goes to the exact routine. Before any array operation a bound computed with Python integers from the
  largest numbers of the file proves that no 64-bit sum or product of these polynomials can reach 2^62; K is chosen
  for each block from the largest coefficients that occur in it, so that the same holds for the sign step
  (`filter_bits` is the smallest K used; when even K = 0 is too much the coefficients are divided by a power of 2,
  rounded down and up, `filter_shift`).

There is no floating-point number in the program.

## Limits (in the record, `limits`)

Every limit that is hit gives a clean `refused` with the limit named:

- the file: a regular file of at most 2 MiB, lines of at most 4096 characters, at most 200,000 data lines;
- at most 60,000 balls, degree of f at most 8, integers of at most 40 digits, a least common denominator of all
  coordinates of at most 256 bits;
- for a file too large for the first way (see above) the numbers must fit the 64-bit way. With all coordinates
  reduced modulo m and written over their common denominator D, let z(c,a) be the largest numerator, over all
  balls, of the coefficient of alpha^a in coordinate c, and let r(t,k)/T be the coefficient of x^k in x^t modulo m.
  For every k the sum over c, a, b of `z(c,a) z(c,b) |r(a+b,k)|`, plus `D^2 T`, must be below 2^62: this bounds
  every coefficient of `<v,w> + 1` and every partial sum of the 64-bit products. For a field of degree 4 with a
  small polynomial it allows numerators of about seven digits. A file that fails this is refused at once, and the
  reason gives the size of the bound. **Advice to contributors:** write the field with a generator whose polynomial
  has small coefficients (the answer in `evidence/` uses 2 cos(pi/10), with integer coordinates below 5000), and
  move the packing so that its numbers are small;
- at most 1,000,000 pairs may need the exact routine in the 64-bit way (`max_exact_pairs`);
- CPU time 240 s, wall time twice that plus 5 s, and 2048 MB of address space on top of what the interpreter and
  numpy occupy when the check starts (numpy needs more than the standard-library checkers).

The answer in `evidence/` (25,599 balls, 1.4 MB) takes 5 s and 190 MB on a laptop, and 11 s of user CPU time (18 to
42 s of wall time) and 125 MB on a shared Linux login node (Python 3.10, numpy 2.2).

## For the maintainer: switching it on, the record, and a remark on the problem

Merging this changes nothing on the site. To use the program: (1) a review of `ball_packing.py`; (2) a decision on
the remark below; (3) a lane for chemistry answers that are files, on the model of `tools/cs_check.py`,
`cs-check.yml` and `tools/cs/on.json` (the program takes the same two arguments as the `tools/cs` programs and
prints `problem`, an integer `value` and `file_sha256`, so `run_checker` of `tools/cs_check.py` can call it as it
is); (4) numpy for the `python3 -I` of that runner; (5) a line for the test in `test.yml`.

The record is the fraction `record_numerator`/`record_denominator` = 7656/607 of the statement
(`statement_sha256` pins the text it was read from). After an accepted answer it should be raised to that answer's
`average`; the functions of `tools/cs_check.py` that raise or index an integer `record` do not apply as they stand.

No finite packing attains the supremum: two copies of a packing that touch at one point have 2n balls and 2E + 1
touching pairs (Kuperberg and Schramm 1994, Remark 1). So any accepted answer can be improved by 1/n in this way,
and two copies of the packing of Eppstein, Kuperberg and Ziegler (72,840 balls, average exactly 7656/607) already
exceed 7656/607 by 1/72840. Counting only the first accepted answer, as for the computer-science problems, avoids a
chain of such answers; the statement could also ask for a fixed larger value.

## Tests

    python3 -I tests/test_chemistry_ball_packing.py        105 checks, about 15 s with numpy (98 and 3 s without)

(104 where the address-space limit cannot be set, as on macOS. Run here on macOS with Python 3.12 and numpy 2.5, and
on Linux with Python 3.10 and numpy 2.2.) The 16-cell (8 balls, 24 touching pairs) and the
600-cell (120 balls, 720 pairs), also against moved records (accepted; a tie is refused); non-monic, non-squarefree
and reducible polynomials, with coordinates that are nonzero polynomials vanishing at alpha; a rational alpha, at an
end of the interval or found by bisection; intervals with no root or two roots; the conjugate root; other
generators of the same field; one coefficient changed, a ball repeated, enlarged or shrunk; balls with negative
fifth coordinate; gaps and overlaps of 2^-13 to 2^-101, with and without a reducible polynomial; numbers too large
for 64 bits; 33 malformed files; every limit of the record, time and memory included; a directory, a missing file,
a record for another program or with a fraction that is not two integers; and the answer of `evidence/` with one digit changed and with one ball left out.

Two other programs, in C and C++ with GMP, written independently of each other, accept the answer of `evidence/`
with the same n and E. They are in the archive of doi:10.5281/zenodo.25600810, with 171 test files whose answers are
known. With its limits on the size of numbers, on the degree and on the work of the first way lifted, the present
program gives the expected verdict on 158 of them
(the same n and E, or a refusal at the same step) and refuses the other 13 for their syntax or size (numbers of more
than 4000 digits, bytes that are not ASCII, a `+` sign, n = 0).
