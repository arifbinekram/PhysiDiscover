"""
recovery.py — Automatically compare a recovered equation with the true equation.

WHY THIS IS NEEDED
------------------
Two equations can look different but be the same, e.g.
    yt*(4.5*yt**2 - 8*g3**2)    and    4.5*yt**3 - 8*g3**2*yt
and GP's answers have small leftover numbers, e.g.  -0.04433*g3**3 - 1.2e-5.
So we cannot just compare text. Instead we:

  1. EXPAND both equations into a sum of terms ("monomials"), e.g.
         0.0285*yt^3  -  0.0507*yt*g3^2  - ...
     Each term = a coefficient x a product of input powers.
  2. Measure how much each term matters on the training data:
         importance = RMS(term values) / std(true target)
     e.g. 1.5 means "a big part of the signal"; 0.001 means "0.1% of the signal".
  3. Compare the SETS of terms and their coefficients.

THE RULES
---------
* An EXTRA term (in GP's equation but not in the true law) is ignored if its
  importance is below EXTRA_TOL = 1%. Such terms are leftovers from noise
  (e.g. a tiny constant -1.2e-5). Larger extra terms count as mistakes.
* A TRUE term always counts, however small. (Law 3's two-loop terms are only
  0.1-3.5% of the signal; missing them is a real failure, not a detail.)

Three levels of success, from strictest to loosest:
* exact       : exactly the true terms, every coefficient within COEF_TOL = 5%
* structure   : exactly the true terms (coefficients may be less accurate)
* main_terms  : every true term with importance >= 5% is present and there are
                no extra terms; small true terms may be missing.
                (Law 3: "found the one-loop part but not the two-loop part".)

Only polynomial equations can be compared term by term. All five true laws are
polynomials. If GP returns something non-polynomial (e.g. with a division by a
variable), it cannot match the true law, so all three levels are False.
"""

import numpy as np
import sympy as sp

EXTRA_TOL = 0.01    # extra terms smaller than 1% of the signal are ignored
COEF_TOL = 0.05     # "exact" needs every coefficient within 5%
MAIN_TOL = 0.05     # "main" true terms are those with importance >= 5%


def term_table(expr, names, X, y_std):
    """Expand `expr` into terms. Returns {exponents: (coefficient, importance)}.

    exponents : tuple of powers, one per input, e.g. (1, 0, 0, 2) = yt * g3^2
    Returns None if the expression is not a polynomial in the inputs.
    """
    syms = sp.symbols(names)
    try:
        poly = sp.Poly(sp.expand(expr), *syms)
    except sp.PolynomialError:
        return None
    if not all(c.is_number for c in poly.coeffs()):
        return None
    table = {}
    for mon, c in poly.terms():
        c = float(c)
        values = c * np.prod(X ** np.array(mon, dtype=float), axis=1)
        table[tuple(mon)] = (c, float(np.sqrt(np.mean(values ** 2)) / y_std))
    return table


def monomial_text(mon, names):
    """(1, 0, 0, 2) with names [yt, g1, g2, g3] -> 'yt*g3^2';  all zeros -> '1'."""
    parts = [n if p == 1 else f"{n}^{p}" for n, p in zip(names, mon) if p > 0]
    return "*".join(parts) if parts else "1"


def compare(found_expr, true_expr, names, X_train, y_true_train):
    """Compare a recovered equation with the true one.

    found_expr, true_expr : SymPy expressions (or strings)
    names                 : input names, e.g. ["g1", "g2", "g3"]
    X_train, y_true_train : training inputs and NOISE-FREE targets (for importances)

    Returns a dict with the three success levels and the details.
    """
    found_expr = sp.sympify(found_expr, locals={n: sp.Symbol(n) for n in names})
    true_expr = sp.sympify(true_expr, locals={n: sp.Symbol(n) for n in names})
    y_std = float(np.std(y_true_train))
    X = np.asarray(X_train, float)

    true_t = term_table(true_expr, names, X, y_std)
    found_t = term_table(found_expr, names, X, y_std)
    n_true = len(true_t)

    if found_t is None:                                   # not a polynomial
        return {"exact": False, "structure": False, "main_terms": False,
                "polynomial": False, "n_true_terms": n_true, "n_found_terms": None,
                "missing_terms": "", "extra_terms": "", "max_coef_error": np.nan}

    # extra terms: in GP's answer but not in the law, and big enough to matter
    extra = [m for m, (c, imp) in found_t.items() if m not in true_t and imp >= EXTRA_TOL]
    missing = [m for m in true_t if m not in found_t]
    missing_main = [m for m in missing if true_t[m][1] >= MAIN_TOL]

    # relative coefficient error of the true terms that were found
    errs = [abs(found_t[m][0] - true_t[m][0]) / abs(true_t[m][0]) for m in true_t if m in found_t]
    max_err = float(max(errs)) if errs else np.nan

    structure = not extra and not missing
    return {
        "exact": bool(structure and max_err <= COEF_TOL),
        "structure": bool(structure),
        "main_terms": bool(not extra and not missing_main),
        "polynomial": True,
        "n_true_terms": n_true,
        "n_found_terms": len([m for m, (c, imp) in found_t.items() if m in true_t or imp >= EXTRA_TOL]),
        "missing_terms": ", ".join(monomial_text(m, names) for m in missing),
        "extra_terms": ", ".join(monomial_text(m, names) for m in extra),
        "max_coef_error": max_err,
    }
