"""
rge.py — Gauge-coupling Renormalization Group Equations (RGEs) for PhysiDiscover.

WHAT THIS FILE DOES
-------------------
This is the "answer key" of the whole project. Every dataset is calculated from
the equations in this file. Later, when Genetic Programming (GP) finds an
equation from the data, we compare it with the equations written here.

THE PHYSICS IN SIMPLE WORDS
---------------------------
There are three fundamental forces in the Standard Model (gravity is not included):
    * g1 : hypercharge force (part of electromagnetism)
    * g2 : weak force (radioactive decay)
    * g3 : strong force (holds atomic nuclei together)

Each g is a "coupling constant": a number that says how strong the force is.
These numbers are NOT really constant. They change slowly with the energy at
which you measure them. The equations that describe this change are the RGEs.

Notation used everywhere in this project:
    * mu            : the energy scale, in GeV
    * M_Z           : the Z-boson mass (91.19 GeV), our starting energy
    * t = ln(mu/M_Z): the "energy variable". t = 0 at M_Z, t = 34.5 at 1e17 GeV
    * alpha_i       : another way to write the strength: alpha_i = g_i^2 / (4*pi)
    * 1/alpha_i     : the inverse; at one loop it changes in a straight line with t

The equations
-------------
One loop (the simplest approximation):
    dg_i/dt = b_i * g_i^3 / (16 pi^2)
"How fast g_i changes" = (a model-dependent number b_i) x g_i cubed, divided by 16 pi^2.

Exact solution of the one-loop equation (a straight line):
    1/alpha_i(t) = 1/alpha_i(M_Z) - b_i/(2 pi) * t

Two loops (a more accurate approximation, the couplings now affect each other):
    dg_i/dt = g_i^3/(16 pi^2) * [ b_i + 1/(16 pi^2) * sum_j B_ij g_j^2 ]

Coefficients (from standard references: Machacek & Vaughn 1983-84;
Langacker & Polonsky 1993; S. Martin, "A Supersymmetry Primer"):
    SM   (Standard Model)               : b = (41/10, -19/6, -7)
    MSSM (Minimal Supersymmetric SM)    : b = (33/5,   1,    -3)

Simplifications (must be stated in the report)
----------------------------------------------
* At two loops, the contributions from Yukawa couplings are ignored.
* For the MSSM, we assume all supersymmetric particles appear at M_Z.
* No corrections at the GUT scale.
These are standard simplifications for a first study.
"""

import numpy as np                      # numerical arrays and math
from scipy.integrate import solve_ivp   # solves differential equations numerically

# ---------------------------------------------------------------------------
# 1. Measured values at the Z-boson mass (starting point of the running)
#    Source: Particle Data Group (PDG) values, MS-bar scheme.
# ---------------------------------------------------------------------------
M_Z = 91.1876             # Z-boson mass in GeV
ALPHA_EM_INV_MZ = 127.95  # 1/alpha of electromagnetism at M_Z
SIN2_THETA_W = 0.23122    # sin^2 of the weak mixing angle at M_Z
ALPHA_S_MZ = 0.1179       # strong coupling alpha_s at M_Z

PI = np.pi
LOOP = 16 * PI**2         # the "16 pi^2" factor that appears in every loop formula (~157.9)

# ---------------------------------------------------------------------------
# 2. Model coefficients
#    b : one-loop numbers, one per force          (shape: 3)
#    B : two-loop numbers, how force j affects i  (shape: 3 x 3)
#    The sign of b_i matters: b > 0 means the force gets STRONGER at high
#    energy, b < 0 means it gets WEAKER (e.g. the strong force, b3 = -7).
# ---------------------------------------------------------------------------
MODELS = {
    "SM": {
        "b": np.array([41 / 10, -19 / 6, -7.0]),
        "B": np.array([
            [199 / 50, 27 / 10, 44 / 5],
            [9 / 10,   35 / 6,  12.0],
            [11 / 10,  9 / 2,  -26.0],
        ]),
    },
    "MSSM": {
        "b": np.array([33 / 5, 1.0, -3.0]),
        "B": np.array([
            [199 / 25, 27 / 5, 88 / 5],
            [9 / 5,    25.0,   24.0],
            [11 / 5,   9.0,    14.0],
        ]),
    },
}


# ---------------------------------------------------------------------------
# 3. Starting values and unit conversions
# ---------------------------------------------------------------------------
def alpha_inv_at_MZ():
    """Return (1/alpha_1, 1/alpha_2, 1/alpha_3) at M_Z.

    The measured quantities (electromagnetic coupling, weak mixing angle,
    strong coupling) are converted into the three gauge couplings:
        1/alpha_1 = (3/5) * cos^2(theta_W) / alpha_em   (3/5 = GUT normalisation)
        1/alpha_2 = sin^2(theta_W) / alpha_em
        1/alpha_3 = 1 / alpha_s
    Result: approximately (59.0, 29.6, 8.5).
    """
    a1_inv = (3 / 5) * (1 - SIN2_THETA_W) * ALPHA_EM_INV_MZ
    a2_inv = SIN2_THETA_W * ALPHA_EM_INV_MZ
    a3_inv = 1 / ALPHA_S_MZ
    return np.array([a1_inv, a2_inv, a3_inv])


def g_at_MZ():
    """Return (g1, g2, g3) at M_Z. Approximately (0.46, 0.65, 1.22)."""
    return alpha_to_g(1 / alpha_inv_at_MZ())


def alpha_to_g(alpha):
    """Convert alpha -> g, using alpha = g^2 / (4 pi)."""
    return np.sqrt(4 * PI * np.asarray(alpha))


def g_to_alpha(g):
    """Convert g -> alpha, using alpha = g^2 / (4 pi)."""
    return np.asarray(g) ** 2 / (4 * PI)


def mu_to_t(mu):
    """Energy in GeV -> t = ln(mu / M_Z)."""
    return np.log(np.asarray(mu) / M_Z)


def t_to_mu(t):
    """t -> energy in GeV (the inverse of mu_to_t)."""
    return M_Z * np.exp(np.asarray(t))


# ---------------------------------------------------------------------------
# 4. Beta functions: "how fast each coupling changes with energy"
#    THESE are the equations Genetic Programming must rediscover (Laws 1, 3, 4).
#
#    Input g has shape (..., 3): the last axis holds (g1, g2, g3).
#    So g can be one point (shape 3) or many points at once (shape N x 3).
#    NumPy then computes all points in one go ("vectorised"), which is fast.
# ---------------------------------------------------------------------------
def beta_one_loop(g, model="SM"):
    """One-loop beta functions: beta_i = b_i * g_i^3 / (16 pi^2).  (Law 1)"""
    g = np.asarray(g)
    b = MODELS[model]["b"]
    return b * g**3 / LOOP          # b is broadcast across all rows of g


def beta_two_loop(g, model="SM"):
    """Two-loop beta functions (gauge part only).  (Law 3)

        beta_i = g_i^3/(16 pi^2) * [ b_i + sum_j B_ij g_j^2 / (16 pi^2) ]

    The second term is the "two-loop correction". It is small (~1% of the total)
    and couples the three forces together: beta_1 now depends on g2 and g3 too.
    """
    g = np.asarray(g)
    b = MODELS[model]["b"]
    B = MODELS[model]["B"]
    g2 = g**2
    # Matrix product: for each point, (g2 @ B.T)[i] = sum_j B[i, j] * g_j^2
    two_loop = g2 @ B.T / LOOP
    return g**3 / LOOP * (b + two_loop)


def beta_top_yukawa(yt, g):
    """One-loop running of the top-quark Yukawa coupling y_t (SM).  (Law 4)

        dy_t/dt = y_t/(16 pi^2) * [ 9/2 y_t^2 - 8 g3^2 - 9/4 g2^2 - 17/20 g1^2 ]

    y_t is the strength of the top quark's coupling to the Higgs field.
    The +9/2 y_t^2 term pushes it up; the three force terms pull it down.
    (17/20 g1^2 is the same as 17/12 g'^2 written with the GUT-normalised g1.)
    Yukawa couplings of the other quarks are tiny, so they are ignored.

    yt has shape (...,), g has shape (..., 3).
    """
    yt = np.asarray(yt)
    g = np.asarray(g)
    bracket = (4.5 * yt**2              # 9/2  * y_t^2
               - 8 * g[..., 2]**2       # 8    * g3^2   (strong)
               - 2.25 * g[..., 1]**2    # 9/4  * g2^2   (weak)
               - 0.85 * g[..., 0]**2)   # 17/20* g1^2   (hypercharge)
    return yt * bracket / LOOP


YT_MZ = 0.97   # approximate value of y_t at M_Z (used only for the reference plot)


# ---------------------------------------------------------------------------
# 5. Solving the equations: from "rate of change" to "value at each energy"
# ---------------------------------------------------------------------------
def alpha_inv_one_loop(t, model="SM"):
    """Exact one-loop solution: 1/alpha_i(t) = 1/alpha_i(M_Z) - b_i/(2 pi) * t.  (Law 2)

    t can be one number or an array. Returns shape (len(t), 3).
    """
    t = np.atleast_1d(t)[:, None]      # make t a column so it broadcasts against b
    b = MODELS[model]["b"]
    return alpha_inv_at_MZ()[None, :] - b[None, :] / (2 * PI) * t


def run_numerically(t_eval, model="SM", loops=1, rtol=1e-10, atol=1e-12):
    """Solve the RGEs step by step on a computer (numerical integration).

    Starts from the measured values at t = 0 (M_Z) and follows dg/dt up to
    the largest t requested. Used for two loops (no simple exact formula) and
    to double-check the exact one-loop formula.

    t_eval : the t values where we want the answer
    loops  : 1 or 2
    rtol, atol : accuracy settings (very strict, so the "truth" is very accurate)
    Returns g with shape (len(t_eval), 3).
    """
    beta = beta_one_loop if loops == 1 else beta_two_loop
    t_eval = np.asarray(t_eval)
    sol = solve_ivp(
        lambda t, g: beta(g, model),    # the right-hand side dg/dt = beta(g)
        (0.0, float(t_eval.max())),     # integrate from t=0 to the largest t
        g_at_MZ(),                      # starting values at M_Z
        t_eval=t_eval,
        method="DOP853",                # a high-accuracy Runge-Kutta method
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y.T                      # solve_ivp returns (3, n); we want (n, 3)


def run_yukawa(t_eval, rtol=1e-10, atol=1e-12):
    """Solve (g1, g2, g3, y_t) together at one loop in the SM.

    y_t depends on the gauge couplings, so all four must be solved together.
    Returns shape (len(t_eval), 4): columns are g1, g2, g3, y_t.
    """
    t_eval = np.asarray(t_eval)

    def rhs(t, s):
        # s = state vector [g1, g2, g3, y_t]; return its rate of change
        g, yt = s[:3], s[3]
        return np.concatenate([beta_one_loop(g, "SM"), [beta_top_yukawa(yt, g)]])

    sol = solve_ivp(rhs, (0.0, float(t_eval.max())),
                    np.concatenate([g_at_MZ(), [YT_MZ]]),
                    t_eval=t_eval, method="DOP853", rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y.T


# ---------------------------------------------------------------------------
# 6. Unification check: where do the lines cross?
# ---------------------------------------------------------------------------
def crossing_points(model="SM"):
    """Find the energy where each PAIR of couplings becomes equal (one loop).

    Two straight lines 1/alpha_i(t) and 1/alpha_j(t) meet where
        a_i - b_i t/(2 pi) = a_j - b_j t/(2 pi)
    =>  t = 2 pi (a_i - a_j) / (b_i - b_j)

    If all three pairs meet at about the same energy, the couplings "unify".
    MSSM: all three meet near 2e16 GeV.  SM: the three meeting points are
    spread over several orders of magnitude, so no unification.
    """
    a0 = alpha_inv_at_MZ()
    b = MODELS[model]["b"]
    out = {}
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        t = 2 * PI * (a0[i] - a0[j]) / (b[i] - b[j])
        out[f"alpha{i+1}=alpha{j+1}"] = {
            "mu_GeV": float(t_to_mu(t)),
            "alpha_inv": float(a0[i] - b[i] / (2 * PI) * t),
        }
    return out
