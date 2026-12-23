"""
gp.py — Genetic Programming for symbolic regression, written from scratch.

WHAT THIS FILE DOES
-------------------
Genetic Programming (GP) searches for a mathematical EQUATION that fits data.
It copies the idea of evolution:

    1. Make a population of random equations.
    2. Score each one (fitness): how well it fits, and how simple it is.
    3. Pick good equations as parents (tournament selection).
    4. Make children: swap parts of two parents (crossover) or change one
       part at random (mutation).
    5. Repeat for many generations. Good building blocks spread; bad ones die out.

HOW AN EQUATION IS STORED: an expression tree in "prefix" order
---------------------------------------------------------------
The equation  3.5 * g3 * g3 * g3  is a tree:

            mul
           /   \\
        mul     g3
       /   \\
     mul    g3
    /   \\
  3.5    g3

We store the tree as a flat list, reading it top-down, left before right
("prefix" order):   ["mul", "mul", "mul", 3.5, "x0", "x0", "x0"]
(here g3 is the first input column, so it is written "x0").

* function tokens: "add", "sub", "mul", "div"  (each takes 2 children)
* variable tokens: "x0", "x1", ...             (x0 = first input column, ...)
* constant tokens: Python floats, e.g. 3.5
A flat list makes copying, crossover and mutation simple: every subtree is a
continuous slice of the list.

FITNESS (lower is better)
-------------------------
    fitness = NMSE + lambda * size

* NMSE = mean squared error / variance of the targets  (0 = perfect fit,
  1 = no better than predicting the average). Unit-free, so the same lambda
  works for every law.
* size = number of nodes in the tree (complexity).
* lambda = the complexity penalty: how much accuracy we are willing to give up
  to get a simpler equation.

LINEAR SCALING (Keijzer, 2003)
------------------------------
Physics laws often have awkward constants (e.g. beta3 = -0.0443 * g3^3).
Finding -0.0443 by random mutation is slow. Instead, for every candidate
shape f(x) we compute the best a and b in

    y ≈ a + b * f(x)

directly with a least-squares formula. GP then only has to find the SHAPE
(g3*g3*g3); the numbers a and b come for free. This is a standard, widely used
GP technique.  ->  scaling="linear"

TERM-WISE SCALING (Arnaldo, Krawiec & O'Reilly, 2014, "Multiple Regression GP")
------------------------------------------------------------------------------
Linear scaling gives ONE overall coefficient. A law such as the top-Yukawa
beta function has FOUR terms, each with its own coefficient:
    0.0285*yt^3 - 0.0507*yt*g3^2 - 0.0143*yt*g2^2 - 0.0054*yt*g1^2
With scaling="terms", the tree is split at its top-level + and - signs into
separate terms, and every term gets its own coefficient by least squares:
    y ≈ c0 + c1*term1 + c2*term2 + ...
GP then only has to find WHICH terms appear; the numbers are fitted exactly.
This is the default (scaling="terms").

CHOOSING THE FINAL EQUATION
---------------------------
During evolution GP remembers, for every equation size, the most accurate
equation it has seen (the "Pareto front": simple-but-rough ... complex-but-exact).
At the end, the final equation is chosen from this front using the
VALIDATION data, never the test data (see select()). Default rule "paired":
take the simplest equation that is not significantly worse than the best one.

HOW TO USE
----------
    gp = GPRegressor(seed=0).fit(X_train, y_train, X_val, y_val, names=["g1", "g2", "g3"])
    gp.sympy_expression()      # the equation found, e.g. -0.04433*g3**3
    gp.predict(X_new)          # predictions from that equation
"""

import math
import numpy as np
import sympy as sp

# ---------------------------------------------------------------------------
# 1. The building blocks ("primitive set")
# ---------------------------------------------------------------------------
FUNCTIONS = ["add", "sub", "mul", "div"]       # all take 2 arguments
ARITY = {f: 2 for f in FUNCTIONS}              # arity = number of children


def protected_div(a, b):
    """a / b, but returns 1 where b is (almost) zero, so evaluation never crashes."""
    with np.errstate(divide="ignore", invalid="ignore"):
        safe = np.abs(b) > 1e-9
        return np.where(safe, a / np.where(safe, b, 1.0), 1.0)


OPS = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": protected_div}


def is_function(tok):
    """True for a function token ('add', 'sub', 'mul', 'div')."""
    return isinstance(tok, str) and tok in ARITY


def is_variable(tok):
    """True for a variable token ('x0', 'x1', ...)."""
    return isinstance(tok, str) and tok.startswith("x")


# ---------------------------------------------------------------------------
# 2. Working with trees stored as prefix lists
# ---------------------------------------------------------------------------
def subtree_end(tokens, start):
    """Index just after the subtree that begins at `start`.

    Idea: count how many nodes we still need to read. A function adds its
    children to the count; a terminal (variable/constant) completes one node.
    """
    need, i = 1, start
    while need > 0:
        tok = tokens[i]
        need += ARITY.get(tok, 0) - 1 if isinstance(tok, str) else -1
        i += 1
    return i


def tree_depth(tokens):
    """Depth of the tree (a single terminal has depth 0)."""
    depth, stack = 0, []          # stack holds "children still expected" per open node
    for tok in tokens:
        depth = max(depth, len(stack))
        if is_function(tok):
            stack.append(ARITY[tok])
        else:
            while stack:          # a terminal completes one child of the open node
                stack[-1] -= 1
                if stack[-1] > 0:
                    break
                stack.pop()
    return depth


def evaluate(tokens, X):
    """Compute the equation for every row of X. Returns an array of length len(X).

    We read the prefix list BACKWARDS with a stack: a terminal pushes its
    values; a function pops its two arguments and pushes the result.
    """
    n = X.shape[0]
    stack = []
    with np.errstate(all="ignore"):           # overflow etc. -> inf/nan, handled in fitness
        for tok in reversed(tokens):
            if is_function(tok):
                a = stack.pop()               # first child
                b = stack.pop()               # second child
                stack.append(OPS[tok](a, b))
            elif is_variable(tok):
                stack.append(X[:, int(tok[1:])])
            else:                             # constant
                stack.append(np.full(n, float(tok)))
    return stack[0]


def to_string(tokens, names=None):
    """Readable infix text, e.g. ['mul','x0','x0'] -> '(g3 * g3)'."""
    symbol = {"add": "+", "sub": "-", "mul": "*", "div": "/"}

    def rec(i):
        # read the subtree starting at position i; return (text, position after it)
        tok = tokens[i]
        if is_function(tok):
            left, j = rec(i + 1)
            right, k = rec(j)
            return f"({left} {symbol[tok]} {right})", k
        if is_variable(tok):
            idx = int(tok[1:])
            return (names[idx] if names else tok), i + 1
        return f"{tok:g}", i + 1

    return rec(0)[0]


def to_sympy(tokens, names):
    """Turn the tree into a SymPy expression, so it can be simplified and compared."""
    syms = sp.symbols(names)

    def rec(i):
        # read the subtree starting at position i; return (SymPy expression, position after it)
        tok = tokens[i]
        if is_function(tok):
            a, j = rec(i + 1)
            b, k = rec(j)
            if tok == "add":
                return a + b, k
            if tok == "sub":
                return a - b, k
            if tok == "mul":
                return a * b, k
            return a / b, k
        if is_variable(tok):
            return syms[int(tok[1:])], i + 1
        return sp.Float(tok), i + 1

    return rec(0)[0]


def top_terms(tokens):
    """Split a tree at its top-level + and - nodes into a list of term subtrees.

    Example: (A + B) - C   ->   [A, B, C]
    (The signs do not matter: each term gets its own fitted coefficient.)
    """
    if tokens and tokens[0] in ("add", "sub"):
        left_end = subtree_end(tokens, 1)
        return top_terms(tokens[1:left_end]) + top_terms(tokens[left_end:])
    return [tokens]


# ---------------------------------------------------------------------------
# 3. The GP algorithm
# ---------------------------------------------------------------------------
class GPRegressor:
    """Genetic Programming symbolic regression.

    Main settings
    -------------
    pop_size      : number of equations in each generation
    generations   : maximum number of generations
    tournament    : how many random equations compete to become a parent
    p_crossover   : probability that a child is made by crossover
    p_subtree_mut : probability of subtree mutation (replace a branch with a new random one)
    p_point_mut   : probability of point mutation (change a single node)
                    (otherwise the parent is copied unchanged: "reproduction")
    max_depth     : trees deeper than this are not allowed (stops "bloat")
    max_size      : trees with more nodes than this are not allowed
    lam           : complexity penalty lambda in  fitness = NMSE + lam * size
    const_range   : random constants are drawn from [-const_range, const_range]
    p_const       : probability that a new terminal is a constant (not a variable)
    elitism       : how many of the best equations are copied unchanged
    patience      : stop early if the best fitness has not improved for this many generations
    selection     : how the final equation is chosen from the Pareto front with validation data
                    "paired"  -> (default) start from the equation with the lowest validation
                                 fitness (NMSE + lam*size); then take the SIMPLEST equation
                                 that is not significantly worse in a PAIRED comparison on the
                                 same validation rows (difference <= 1 standard error of the
                                 row-by-row difference). Rejects equations that beat a simpler
                                 one only by luck, but keeps consistent, real improvements.
                    "fitness" -> the lowest validation NMSE + lam*size
                    "1se"     -> the simplest equation whose validation NMSE is within one
                                 standard error of the lowest NMSE (Breiman et al. 1984)
                    (All three are compared in Group 4.)
    scaling       : "linear" -> y ≈ a + b*f(x)  (one overall coefficient)
                    "terms"  -> y ≈ c0 + c1*term1 + c2*term2 + ... (one coefficient per term)
    seed          : random seed (same seed -> same result)
    """

    # Default settings, chosen in Group 3 and checked in Group 4 (a lambda study
    # at 5% noise found 1e-4 better than 1e-5 or 1e-3).
    def __init__(self, pop_size=1000, generations=150, tournament=5,
                 p_crossover=0.8, p_subtree_mut=0.1, p_point_mut=0.05,
                 max_depth=7, max_size=31, init_depth=(2, 4), lam=1e-4,
                 const_range=3.0, p_const=0.2, elitism=2, patience=50,
                 scaling="terms", selection="paired", seed=0, verbose=False):
        """Store all settings as attributes (self.pop_size, self.lam, ...)."""
        self.__dict__.update(locals())
        del self.__dict__["self"]

    # ----- random trees ---------------------------------------------------
    def _random_terminal(self):
        """A random leaf: a constant (probability p_const) or a random input variable."""
        if self.rng.random() < self.p_const:
            return round(float(self.rng.uniform(-self.const_range, self.const_range)), 3)
        return f"x{self.rng.integers(self.n_vars)}"

    def _random_tree(self, depth, method):
        """Make a random tree.

        method "full": every branch reaches exactly `depth`.
        method "grow": branches may stop early (terminal chosen at random).
        """
        # In "grow" mode, stop early with probability (number of terminal types) /
        # (terminal types + function types), the classic Koza choice.
        if depth == 0 or (method == "grow" and self.rng.random() < self.n_vars / (self.n_vars + len(FUNCTIONS))):
            return [self._random_terminal()]
        f = FUNCTIONS[self.rng.integers(len(FUNCTIONS))]
        out = [f]
        for _ in range(ARITY[f]):
            out += self._random_tree(depth - 1, method)
        return out

    def _init_population(self):
        """Ramped half-and-half: equal shares of each depth, half 'full', half 'grow'.
        Gives a varied starting population of small and large trees.
        (A 'full' tree of depth 4 has 31 nodes = max_size, so the starting
        trees already respect the size limit.)"""
        lo, hi = self.init_depth
        depths = list(range(lo, hi + 1))
        pop = []
        while len(pop) < self.pop_size:
            d = depths[len(pop) % len(depths)]
            method = "full" if (len(pop) // len(depths)) % 2 == 0 else "grow"
            pop.append(self._random_tree(d, method))
        return pop

    # ----- fitness ----------------------------------------------------------
    @staticmethod
    def linear_scale(f, y):
        """Best a, b for  y ≈ a + b*f  (least squares). Returns (a, b)."""
        f_mean, y_mean = f.mean(), y.mean()
        var_f = np.mean((f - f_mean) ** 2)
        if not np.isfinite(var_f) or var_f < 1e-30:
            return y_mean, 0.0                     # f is constant: just predict the mean
        b = np.mean((f - f_mean) * (y - y_mean)) / var_f
        return y_mean - b * f_mean, b

    def _features(self, tokens, X):
        """The columns that get coefficients: [f(x)] for "linear", [term1, term2, ...] for "terms"."""
        parts = [tokens] if self.scaling == "linear" else top_terms(tokens)
        return np.column_stack([evaluate(p, X) for p in parts])

    def _fit_coefs(self, F, y):
        """Least-squares coefficients for  y ≈ c0 + F @ c.  Returns array [c0, c1, ...]."""
        if self.scaling == "linear":
            a, b = self.linear_scale(F[:, 0], y)
            return np.array([a, b])
        A = np.column_stack([np.ones(len(y)), F])
        coefs, *_ = np.linalg.lstsq(A, y, rcond=None)
        return coefs

    @staticmethod
    def _apply(coefs, F):
        """Prediction  c0 + c1*F[:,0] + c2*F[:,1] + ..."""
        return coefs[0] + F @ coefs[1:]

    def _score(self, tokens, X, y, var_y):
        """Return (fitness, nmse, coefs) for one tree on data (X, y)."""
        F = self._features(tokens, X)
        if not np.all(np.isfinite(F)):
            return math.inf, math.inf, None
        coefs = self._fit_coefs(F, y)
        nmse = float(np.mean((self._apply(coefs, F) - y) ** 2) / var_y)
        if not math.isfinite(nmse):
            return math.inf, math.inf, None
        return nmse + self.lam * len(tokens), nmse, coefs

    def _fitness(self, tokens):
        """Training fitness, with a cache: identical trees are scored only once."""
        key = tuple(tokens)
        if key not in self.cache:
            self.cache[key] = self._score(tokens, self.X, self.y, self.var_y)
        return self.cache[key]

    def _predict_tree(self, tokens, X):
        """Prediction of any tree, with its coefficients fitted on TRAIN."""
        coefs = self._fitness(tokens)[2]
        if coefs is None:
            return np.full(len(X), np.nan)
        return self._apply(coefs, self._features(tokens, np.asarray(X, float)))

    # ----- selection ----------------------------------------------------------
    def _tournament(self, pop, fit):
        """Pick `tournament` random equations; the one with the best fitness wins."""
        idx = self.rng.integers(len(pop), size=self.tournament)
        return pop[min(idx, key=lambda i: fit[i])]

    # ----- variation: crossover and mutation -----------------------------
    def _random_node(self, tokens):
        """Choose a node to cut at. Koza's rule: 90% of the time pick a function
        node (so crossover swaps meaningful pieces, not just single leaves)."""
        funcs = [i for i, t in enumerate(tokens) if is_function(t)]
        if funcs and self.rng.random() < 0.9:
            return funcs[self.rng.integers(len(funcs))]
        return int(self.rng.integers(len(tokens)))

    def _valid(self, tokens):
        """True if the tree respects the size and depth limits."""
        return len(tokens) <= self.max_size and tree_depth(tokens) <= self.max_depth

    def crossover(self, mom, dad):
        """Subtree crossover: replace a random branch of mom with a random branch of dad."""
        i = self._random_node(mom); i_end = subtree_end(mom, i)
        j = self._random_node(dad); j_end = subtree_end(dad, j)
        child = mom[:i] + dad[j:j_end] + mom[i_end:]
        return child if self._valid(child) else list(mom)   # too big -> keep parent

    def subtree_mutation(self, parent):
        """Replace a random branch with a brand-new small random tree."""
        i = self._random_node(parent); i_end = subtree_end(parent, i)
        new = self._random_tree(int(self.rng.integers(0, 4)), "grow")
        child = parent[:i] + new + parent[i_end:]
        return child if self._valid(child) else list(parent)

    def point_mutation(self, parent):
        """Change ONE node: a function becomes another function, a variable another
        variable, a constant is nudged a little. The tree shape stays the same."""
        child = list(parent)
        i = int(self.rng.integers(len(child)))
        tok = child[i]
        if is_function(tok):
            child[i] = FUNCTIONS[self.rng.integers(len(FUNCTIONS))]
        elif is_variable(tok):
            child[i] = f"x{self.rng.integers(self.n_vars)}"
        else:
            child[i] = round(tok + float(self.rng.normal(0, 0.5)), 3)
        return child

    # ----- the evolution loop ------------------------------------------------
    def fit(self, X, y, X_val=None, y_val=None, names=None):
        """Evolve equations on (X, y).

        If validation data is given, the final equation is chosen from the
        Pareto front (best accuracy for each size) with the VALIDATION set,
        using the rule in `selection` (default "paired", see select()).
        This guards against picking an over-complicated equation that fits noise.
        """
        self.rng = np.random.default_rng(self.seed)
        self.X, self.y = np.asarray(X, float), np.asarray(y, float).ravel()
        self.var_y = float(np.var(self.y)) or 1.0
        self.n_vars = self.X.shape[1]
        self.names = names or [f"x{k}" for k in range(self.n_vars)]
        self.cache = {}
        self.history = []                                 # one record per generation

        pop = self._init_population()
        best, stall = None, 0
        for gen in range(self.generations):
            scores = [self._fitness(t) for t in pop]
            fit = [s[0] for s in scores]
            order = np.argsort(fit)
            gen_best = pop[order[0]]
            finite = [v for v in fit if math.isfinite(v)]
            self.history.append({
                "generation": gen,
                "best_fitness": fit[order[0]],
                "best_nmse": scores[order[0]][1],
                "best_size": len(gen_best),
                "median_fitness": float(np.median(finite)) if finite else math.inf,
                "mean_size": float(np.mean([len(t) for t in pop])),
            })
            if best is None or fit[order[0]] < self._fitness(best)[0] - 1e-12:
                best, stall = list(gen_best), 0
            else:
                stall += 1
            if self.verbose and gen % 10 == 0:
                print(f"gen {gen:3d}  best fitness {fit[order[0]]:.3e}  "
                      f"nmse {scores[order[0]][1]:.3e}  size {len(gen_best)}")
            if stall >= self.patience:
                break

            # --- build the next generation ---
            # Each child: crossover (80%), subtree mutation (10%), point mutation (5%)
            # or an unchanged copy of the parent (5%). Parents come from tournaments.
            new_pop = [list(pop[k]) for k in order[:self.elitism]]   # elitism
            while len(new_pop) < self.pop_size:
                r = self.rng.random()
                parent = self._tournament(pop, fit)
                if r < self.p_crossover:
                    child = self.crossover(parent, self._tournament(pop, fit))
                elif r < self.p_crossover + self.p_subtree_mut:
                    child = self.subtree_mutation(parent)
                elif r < self.p_crossover + self.p_subtree_mut + self.p_point_mut:
                    child = self.point_mutation(parent)
                else:
                    child = list(parent)                          # reproduction
                new_pop.append(child)
            pop = new_pop

        self.best_train_ = best
        self.pareto_ = self._pareto_front()
        if X_val is not None:
            self.best_ = self.select(X_val, y_val, self.selection)
        else:
            self.best_ = best
        _, self.train_nmse_, self.coefs_ = self._fitness(self.best_)
        return self

    def val_row_errors(self, tok, X_val, y_val):
        """Squared error on each validation row, divided by var(y_val).

        Its mean is the validation NMSE. Coefficients come from TRAIN
        (no peeking at validation). Returns None if the prediction is not finite.
        """
        yv = np.asarray(y_val, float).ravel()
        p = self._predict_tree(tok, X_val)
        if not np.all(np.isfinite(p)):
            return None
        return (p - yv) ** 2 / (float(np.var(yv)) or 1.0)

    def select(self, X_val, y_val, rule="paired", candidates=None):
        """Choose the final equation from the candidates (default: the Pareto front).

        rule: "paired" (default), "fitness" or "1se"; see the class docstring.
        candidates: optional list of trees (Group 4 passes the Pareto fronts of
        several seeds pooled together).
        """
        cands = []
        for tok in (candidates if candidates is not None else self.pareto_):
            e = self.val_row_errors(tok, X_val, y_val)
            if e is not None:
                cands.append({"tok": tok, "e": e, "nmse": float(e.mean()),
                              "fit": float(e.mean()) + self.lam * len(tok)})
        if not cands:
            return self.best_train_
        if rule == "fitness":
            return min(cands, key=lambda c: c["fit"])["tok"]
        if rule == "1se":
            best = min(cands, key=lambda c: c["nmse"])
            se = best["e"].std() / math.sqrt(len(best["e"]))
            ok = [c for c in cands if c["nmse"] <= best["nmse"] + se]
        elif rule == "paired":
            best = min(cands, key=lambda c: c["fit"])
            ok = []
            for c in cands:
                d = c["e"] - best["e"]                       # row-by-row difference
                se_d = d.std() / math.sqrt(len(d))           # its standard error
                if c["fit"] - best["fit"] <= se_d:           # not significantly worse
                    ok.append(c)
        else:
            raise ValueError(rule)
        return min(ok, key=lambda c: (len(c["tok"]), c["fit"]))["tok"]   # simplest

    def _pareto_front(self):
        """For each tree size, the most accurate equation found; then keep only
        sizes where accuracy actually improves on all smaller equations."""
        by_size = {}
        for key, (_, nmse, _) in self.cache.items():
            n = len(key)
            if math.isfinite(nmse) and (n not in by_size or nmse < by_size[n][0]):
                by_size[n] = (nmse, list(key))
        front, best_so_far = [], math.inf
        for n in sorted(by_size):
            nmse, tok = by_size[n]
            if nmse < best_so_far:
                front.append(tok)
                best_so_far = nmse
        return front

    # ----- using the result -------------------------------------------------
    def predict(self, X):
        """Predictions of the final equation (coefficients fitted on train)."""
        return self._predict_tree(self.best_, X)

    def raw_expression(self):
        """The evolved tree as text, BEFORE the coefficients are attached."""
        return to_string(self.best_, self.names)

    def sympy_expression(self, digits=4):
        """Final equation with its fitted coefficients, simplified, numbers rounded to `digits`."""
        parts = [self.best_] if self.scaling == "linear" else top_terms(self.best_)
        c = self.coefs_
        expr = sp.Float(c[0]) + sum(sp.Float(c[k + 1]) * to_sympy(p, self.names)
                                    for k, p in enumerate(parts))
        expr = sp.expand(sp.simplify(expr))
        # Drop numerical round-off: a constant term far smaller than the data
        # (e.g. 1e-17) is just floating-point leftover, not part of the law.
        tiny = 1e-9 * max(float(np.std(self.y)), 1e-300)
        expr = sp.Add(*[t for t in sp.Add.make_args(expr)
                        if not (t.is_number and abs(float(t)) < tiny)])
        # Round decimal numbers for readability (only Floats, so g**3 stays g**3)
        expr = expr.xreplace({n: sp.Float(float(f"{float(n):.{digits}g}"))
                              for n in expr.atoms(sp.Float)})
        return expr

    def pareto_table(self, X_val=None, y_val=None):
        """Size vs. accuracy of the equations on the Pareto front."""
        rows = []
        for tok in self.pareto_:
            nmse = self._fitness(tok)[1]
            row = {"size": len(tok), "train_nmse": nmse, "shape": to_string(tok, self.names)}
            if X_val is not None:
                p = self._predict_tree(tok, X_val)
                yv = np.asarray(y_val, float).ravel()
                row["val_nmse"] = float(np.mean((p - yv) ** 2) / (np.var(yv) or 1.0))
            rows.append(row)
        return rows
