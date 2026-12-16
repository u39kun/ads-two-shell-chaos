"""Symbolic derivation of the invariant measure, step by step (Sec. II C and Appendix A of the paper).

Every step of the derivation is stated as an identity and reduced to zero exactly with sympy; no step is checked only
numerically. Square roots are avoided by treating each factor beta_i = sqrt(v_i^2 + f) as a symbol constrained by
beta_i^2 = v_i^2 + f, and reducing numerators modulo these relations (they form a Groebner basis). The reductions
use no sign information, so the crossing identities hold for head-on and overtaking crossings alike. Denominators
(f, nu_i, v_i, v_i', X_i, X_A - X_B) are assumed nonzero, as in the paper.

Notation: v_i = dR_i/dtau is the signed proper radial velocity (R-dot in the paper), f = f(R; M_mid), nu_i = mu_i(R)/R,
X_i = dR_i/dt, and g = 1/X_B - 1/X_A with fixed material labels A, B. The metric function is f(R; M) = k(R) - 2M/R
with k(R) unspecified (k = 1 + R^2 in AdS with L = 1; 1 - Lambda R^2/3 for any cosmological constant).
usage: python addendum/measure_derivation.py
"""

import itertools
import sys
import sympy as sp

RESULTS = []


def report(group, name, ok):
    RESULTS.append(bool(ok))
    print(f"[{'OK ' if ok else 'FAIL'}] {group}: {name}")


# ---------------------------------------------------------------- exterior algebra on coordinate bases
# A form is a dict {sorted index tuple: coefficient}; indices refer to a list of coordinate symbols.


def clean(form):
    out = {}
    for idx, c in form.items():
        c = sp.simplify(c)
        if c != 0:
            out[idx] = c
    return out


def wedge(a, b):
    out = {}
    for (I, c), (J, d) in itertools.product(a.items(), b.items()):
        K = I + J
        if len(set(K)) < len(K):
            continue
        perm = sorted(range(len(K)), key=lambda k: K[k])
        sign = sp.combinatorics.Permutation(perm).signature()
        key = tuple(sorted(K))
        out[key] = out.get(key, 0) + sign * c * d
    return clean(out)


def interior(V, a):
    """iota_V a, with V a list of vector components."""
    out = {}
    for I, c in a.items():
        for k, i in enumerate(I):
            key = I[:k] + I[k + 1 :]
            out[key] = out.get(key, 0) + (-1) ** k * V[i] * c
    return clean(out)


def ext_d(a, xs):
    out = {}
    for I, c in a.items():
        for j, x in enumerate(xs):
            for K, e in wedge({(j,): sp.diff(c, x)}, {I: 1}).items():
                out[K] = out.get(K, 0) + e
    return clean(out)


def pullback(a, xs, images, us):
    """Pull back a form on coordinates xs through x_i = images[i](us)."""
    sub = dict(zip(xs, images))
    dx = [{(j,): sp.diff(img, u) for j, u in enumerate(us)} for img in images]
    out = {}
    for I, c in a.items():
        term = {(): c.subs(sub, simultaneous=True)}
        for i in I:
            term = wedge(term, dx[i])
        for K, e in term.items():
            out[K] = out.get(K, 0) + e
    return clean(out)


def same(a, b):
    return clean({k: a.get(k, 0) - b.get(k, 0) for k in set(a) | set(b)}) == {}


# ---------------------------------------------------------------- reduction modulo beta_i^2 = v_i^2 + f
f = sp.Symbol("f", positive=True)
nuA, nuB = sp.symbols("nu_A nu_B", positive=True)
vA, vB = sp.symbols("v_A v_B", real=True)
bA, bB = sp.symbols("beta_A beta_B", positive=True)
REL = [bA**2 - vA**2 - f, bB**2 - vB**2 - f]


def zero_mod(expr, rel=REL):
    num = sp.numer(sp.together(sp.expand(expr)))
    if num == 0:
        return True
    gens = [bA, bB] + sorted(num.free_symbols - {bA, bB}, key=str)
    return sp.reduced(sp.expand(num), rel, *gens, order="lex")[1] == 0


# ================================================================ 1. Shell kinematics and junction conditions
G = "1 junction"
R, mu, Mm, Mp, v = sp.symbols("R mu M_- M_+ v", real=True)
k = sp.Function("k")
fR = lambda M: k(R) - 2 * M / R
fm, fp, bm, bp, nu = sp.symbols("f_- f_+ beta_- beta_+ nu", positive=True)
rel_pm = [bm**2 - v**2 - fm, bp**2 - v**2 - fp]
# beta_- - beta_+ = nu with beta_pm^2 = v^2 + f_pm: subtract the squared relations and solve the linear equation
sol = sp.solve([rel_pm[0] - rel_pm[1], bm - bp - nu], [bm, bp], dict=True)[0]
report(G, "beta_+ = (f_- - f_+ - nu^2)/(2 nu)", sp.simplify(sol[bp] - (fm - fp - nu**2) / (2 * nu)) == 0)
report(G, "beta_- = (f_- - f_+ + nu^2)/(2 nu)", sp.simplify(sol[bm] - (fm - fp + nu**2) / (2 * nu)) == 0)
mass_form = {fm: fR(Mm), fp: fR(Mp), nu: mu / R}
report(G, "beta_- = (M_+ - M_-)/mu + mu/(2R)", sp.simplify(sol[bm].subs(mass_form) - ((Mp - Mm) / mu + mu / (2 * R))) == 0)
report(G, "beta_+ = (M_+ - M_-)/mu - mu/(2R)", sp.simplify(sol[bp].subs(mass_form) - ((Mp - Mm) / mu - mu / (2 * R))) == 0)
report(G, "Eq. (junction): M_+ - M_- = mu beta_- - mu^2/(2R)", sp.simplify(mu * sol[bm].subs(mass_form) - mu**2 / (2 * R) - (Mp - Mm)) == 0)
Vpot = 1 + R**2 - (Mp + Mm) / R - (Mp - Mm) ** 2 / mu**2 - mu**2 / (4 * R**2)
ads = {k(R): 1 + R**2}
report(G, "Eq. (potential): v^2 = beta_-^2 - f_- = -V(R) in AdS", sp.simplify((sol[bm] ** 2 - fm).subs(mass_form).subs(ads) + Vpot) == 0)

# Static frame of a region with metric -f dt^2 + dr^2/f on the (t, r) plane
gmet = sp.diag(-f, 1 / f)
ginv = gmet.inv()
U = lambda b, vv: sp.Matrix([b / f, vv])  # four-velocity: dt/dtau = beta/f, dr/dtau = v
N = lambda b, vv: sp.Matrix([vv / f, b])  # outward unit normal
dotv = lambda a, b: (a.T * gmet * b)[0]
lower = lambda a: gmet * a
dotc = lambda a, b: (a.T * ginv * b)[0]  # covector-covector
dR = sp.Matrix([0, 1])  # grad R = dr in the static frame
rel1 = [bA**2 - vA**2 - f]
report(G, "u.u = -1 with dt/dtau = beta/f (metric -dtau^2 = -f dt^2 + dR^2/f)", zero_mod(dotv(U(bA, vA), U(bA, vA)) + 1, rel1))
report(G, "n.n = 1, u.n = 0", zero_mod(dotv(N(bA, vA), N(bA, vA)) - 1, rel1) and zero_mod(dotv(U(bA, vA), N(bA, vA)), rel1))
report(G, "grad R . grad R = f", sp.simplify(dotc(dR, dR) - f) == 0)
report(G, "u . grad R = v (tangential), n . grad R = beta (normal)", (U(bA, vA).T * dR)[0] == vA and (N(bA, vA).T * dR)[0] == bA)
report(G, "X = dR/dt = (dR/dtau)/(dt/dtau) = f v/beta", sp.simplify(U(bA, vA)[1] / U(bA, vA)[0] - f * vA / bA) == 0)

# ================================================================ 2. Flight
G = "2 flight"
tA, tB, M, s = sp.symbols("t_A t_B M_mid s", real=True)
xs = [tA, tB, M]
Omega = {(0, 1, 2): sp.Integer(1)}  # dt_A ^ dt_B ^ dM_mid
Vf = [1, 1, 0]  # V = d/dt_A + d/dt_B
cA, cB = sp.Function("c_A"), sp.Function("c_B")
report(G, "Omega unchanged by M_mid-dependent reference shifts t_i -> t_i + c_i(M_mid)", same(pullback(Omega, xs, [tA + cA(M), tB + cB(M), M], xs), Omega))
report(G, "flight (t_A, t_B) -> (t_A + s, t_B + s) at fixed M_mid preserves Omega", same(pullback(Omega, xs, [tA + s, tB + s, M], xs), Omega))
flux = interior(Vf, Omega)
report(G, "iota_V Omega = (dt_B - dt_A) ^ dM_mid", same(flux, wedge({(0,): -1, (1,): 1}, {(2,): 1})))
LV = clean({K: ext_d(interior(Vf, flux), xs).get(K, 0) + interior(Vf, ext_d(flux, xs)).get(K, 0) for K in [(0, 1), (0, 2), (1, 2)]})
report(G, "L_V (iota_V Omega) = d iota_V iota_V Omega + iota_V d iota_V Omega = 0", LV == {})
# map induced between transverse surfaces: point phi(a, b) of the first surface flows to phi + sigma(a, b) V
a_, b_ = sp.symbols("a b", real=True)
TA, TB, Mf, sig = (sp.Function(nm)(a_, b_) for nm in ("T_A", "T_B", "m", "sigma"))
start = pullback(flux, xs, [TA, TB, Mf], [a_, b_])
end = pullback(flux, xs, [TA + sig, TB + sig, Mf], [a_, b_])
report(G, "the flight map between two transverse surfaces preserves the flux form iota_V Omega", same(start, end))
rA, rB = sp.Function("r_A"), sp.Function("r_B")
h = {(0,): sp.diff(rA(tA, M), tA), (1,): -sp.diff(rB(tB, M), tB), (2,): sp.diff(rA(tA, M) - rB(tB, M), M)}
XA_, XB_ = sp.diff(rA(tA, M), tA), sp.diff(rB(tB, M), tB)
report(G, "crossing surface r_A(t_A) = r_B(t_B) is transverse to V iff X_A - X_B != 0", sp.simplify(interior(Vf, h)[()] - (XA_ - XB_)) == 0)
# chart (R, M_mid) on the crossing surface: t_i = tau_i(R, M_mid) with r_i(tau_i, M_mid) = R
Rs, Ms = sp.symbols("R M", real=True)
tauA, tauB = sp.Function("tau_A")(Rs, Ms), sp.Function("tau_B")(Rs, Ms)
implicit = {}
for tau, r in ((tauA, rA), (tauB, rB)):
    eq = r(tau, Ms) - Rs
    for var in (Rs, Ms):
        d = sp.diff(tau, var)
        implicit[d] = sp.solve(sp.diff(eq, var), d)[0]
XAc = sp.Subs(sp.Derivative(rA(tA, Ms), tA), tA, tauA).doit()
XBc = sp.Subs(sp.Derivative(rB(tB, Ms), tB), tB, tauB).doit()
dRtau = {sp.diff(tauA, Rs): implicit[sp.diff(tauA, Rs)], sp.diff(tauB, Rs): implicit[sp.diff(tauB, Rs)]}
report(G, "d tau_i/dR at fixed M_mid = 1/X_i", all(sp.simplify(implicit[sp.diff(t, Rs)] - 1 / X) == 0 for t, X in ((tauA, XAc), (tauB, XBc))))
pb = pullback(flux, xs, [tauA, tauB, Ms], [Rs, Ms])
pb = {K: sp.simplify(c.subs(implicit)) for K, c in pb.items()}
report(G, "pullback of iota_V Omega to (R, M_mid) = (1/X_B - 1/X_A) dR ^ dM_mid = omega", same(pb, {(0, 1): 1 / XBc - 1 / XAc}))
# simple fold: shell speed vanishes at R_t (V(R_t) = 0, V'(R_t) != 0); 1/X ~ 1/v is integrable across it
x, eps, c = sp.symbols("x epsilon c", positive=True)
Vfun = sp.Function("V")
Rt = sp.Symbol("R_t", real=True)
v2 = sp.series(-Vfun(Rt + x), x, 0, 2).removeO().subs(Vfun(Rt), 0).doit()
report(G, "near a simple fold v^2 = -V'(R_t) (R - R_t) + O((R - R_t)^2), so v ~ sqrt(distance)", sp.simplify(v2 + sp.Subs(sp.Derivative(Vfun(x), x), x, Rt).doit() * x) == 0)
report(G, "an inverse-square-root density is integrable: int_0^eps dx/sqrt(c x) = 2 sqrt(eps/c)", sp.simplify(sp.integrate(1 / sp.sqrt(c * x), (x, 0, eps)) - 2 * sp.sqrt(eps / c)) == 0)

# ================================================================ 3. Crossing (A inside just before)
G = "3 crossing"
uA_, uB_, nA_, nB_ = U(bA, vA), U(bB, vB), N(bA, vA), N(bB, vB)
gam = (bA * bB - vA * vB) / f
S = (bB * vA - bA * vB) / f
report(G, "gamma = -u_A.u_B = (beta_A beta_B - v_A v_B)/f", zero_mod(-dotv(uA_, uB_) - gam))
report(G, "S = u_A.n_B = (beta_B v_A - beta_A v_B)/f and u_B.n_A = -S", zero_mod(dotv(uA_, nB_) - S) and zero_mod(dotv(uB_, nA_) + S))
report(G, "n_A.n_B = gamma", zero_mod(dotv(nA_, nB_) - gam))
report(G, "gamma^2 - S^2 = 1 (cosh and sinh of the relative rapidity)", zero_mod(gam**2 - S**2 - 1))
# grad R jumps across a shell by J = -nu n (lowered): tangential part continuous, normal part drops by nu (Sec. 1)
for nm, (uu, nn, nn_nu) in {"A": (uA_, nA_, nuA), "B": (uB_, nB_, nuB)}.items():
    J = -nn_nu * lower(nn)
    ok = zero_mod((uu.T * J)[0]) and zero_mod((nn.T * J)[0] + nn_nu)
    report(G, f"jump across {nm}: J = -nu_{nm} n_{nm} has u.J = 0 and n.J = -nu_{nm}", ok)
k_mid = dR
k_in = k_mid + nuA * lower(nA_)  # inside A
k_out = k_mid - nuB * lower(nB_)  # outside B
k_new = k_in - nuB * lower(nB_)  # after: between B (inner) and A (outer)
f_in, f_out, f_new = dotc(k_in, k_in), dotc(k_out, k_out), dotc(k_new, k_new)
report(G, "junction A: n_A . grad R inside A = beta_A + nu_A, f_in = (beta_A + nu_A)^2 - v_A^2", zero_mod((nA_.T * k_in)[0] - bA - nuA) and zero_mod(f_in - ((bA + nuA) ** 2 - vA**2)))
report(G, "junction B: n_B . grad R outside B = beta_B - nu_B, f_out = (beta_B - nu_B)^2 - v_B^2", zero_mod((nB_.T * k_out)[0] - bB + nuB) and zero_mod(f_out - ((bB - nuB) ** 2 - vB**2)))
report(G, "beta_A = (f_in - f - nu_A^2)/(2 nu_A)", zero_mod(bA - (f_in - f - nuA**2) / (2 * nuA)))
report(G, "beta_B = (f - f_out + nu_B^2)/(2 nu_B)", zero_mod(bB - (f - f_out + nuB**2) / (2 * nuB)))
report(G, "after the crossing, A and B border the new middle region: k_new = k_out + nu_A n_A", zero_mod(sum((k_new - k_out - nuA * lower(nA_)).applyfunc(abs))))
report(G, "f' = f_in + f_out - f - 2 nu_A nu_B gamma", zero_mod(f_new - (f_in + f_out - f - 2 * nuA * nuB * gam)))
muA, muB, Min, Mout, Mmid, Mnew = sp.symbols("mu_A mu_B M_in M_out M_mid M_mid'", real=True)
Mnew_sol = sp.solve(sp.Eq(fR(Mnew), fR(Min) + fR(Mout) - fR(Mmid) - 2 * (muA / R) * (muB / R) * sp.Symbol("gamma")), Mnew)[0]
report(G, "Eq. (crossing): M' = M_in + M_out - M + mu_A mu_B gamma/R (any k(R))", sp.simplify(Mnew_sol - (Min + Mout - Mmid + muA * muB * sp.Symbol("gamma") / R)) == 0)
vA2, vB2 = (uA_.T * k_new)[0], (uB_.T * k_new)[0]
report(G, "v_A' = v_A - nu_B S (A moves from inside B to outside)", zero_mod(vA2 - (vA - nuB * S)))
report(G, "v_B' = v_B - nu_A S (B moves from outside A to inside)", zero_mod(vB2 - (vB - nuA * S)))
report(G, "each shell's v is continuous across its own sheet: v_A' = u_A.k_out, v_B' = u_B.k_in", zero_mod(vA2 - (uA_.T * k_out)[0]) and zero_mod(vB2 - (uB_.T * k_in)[0]))
bA2, bB2 = (nA_.T * k_new)[0], (nB_.T * k_new)[0]
report(G, "beta_i' = n_i . grad R in the new middle region satisfies beta_i'^2 = v_i'^2 + f'", zero_mod(bA2**2 - vA2**2 - f_new) and zero_mod(bB2**2 - vB2**2 - f_new))
S2 = (bB2 * vA2 - bA2 * vB2) / f_new
gam2 = (bA2 * bB2 - vA2 * vB2) / f_new
report(G, "identity 1: S' = S (and gamma' = gamma)", zero_mod(S2 - S) and zero_mod(gam2 - gam))
X = lambda vv, bb, ff: ff * vv / bb
g_before = 1 / X(vB, bB, f) - 1 / X(vA, bA, f)
g_after = 1 / X(vB2, bB2, f_new) - 1 / X(vA2, bA2, f_new)
report(G, "identity 2: g = 1/X_B - 1/X_A = S/(v_A v_B)", zero_mod(g_before - S / (vA * vB)))
report(G, "identity 2: g' = 1/X_B' - 1/X_A' = S'/(v_A' v_B')", zero_mod(g_after - S2 / (vA2 * vB2)))

# identity 3, as derived by hand in App. A: d/df at fixed R, f_in, f_out, nu_A, nu_B along beta_i^2 = v_i^2 + f
dvA, dvB = sp.symbols("dv_A dv_B")
dbA = sp.diff((sp.Symbol("f_in") - f - nuA**2) / (2 * nuA), f)  # from the beta_A formula
dbB = sp.diff((f - sp.Symbol("f_out") + nuB**2) / (2 * nuB), f)
dvA_sol = sp.solve(2 * vA * dvA - 2 * bA * dbA + 1, dvA)[0]  # d/df (v_A^2 - beta_A^2 + f) = 0
dvB_sol = sp.solve(2 * vB * dvB - 2 * bB * dbB + 1, dvB)[0]


def D(expr):
    """Total derivative d/df along the crossing family at fixed R, f_in, f_out."""
    return sp.diff(expr, f) + sp.diff(expr, bA) * dbA + sp.diff(expr, bB) * dbB + sp.diff(expr, vA) * dvA_sol + sp.diff(expr, vB) * dvB_sol


report(G, "d beta_A/df = -1/(2 nu_A), d beta_B/df = 1/(2 nu_B)", sp.simplify(dbA + 1 / (2 * nuA)) == 0 and sp.simplify(dbB - 1 / (2 * nuB)) == 0)
report(G, "dv_A/df = -(beta_A + nu_A)/(2 nu_A v_A)", zero_mod(dvA_sol + (bA + nuA) / (2 * nuA * vA)))
report(G, "dv_B/df = (beta_B - nu_B)/(2 nu_B v_B)", zero_mod(dvB_sol - (bB - nuB) / (2 * nuB * vB)))
report(G, "f S^2 = v_A^2 + v_B^2 - 2 gamma v_A v_B", zero_mod(f * S**2 - (vA**2 + vB**2 - 2 * gam * vA * vB)))
dgam = D(gam)
report(G, "dgamma/df = -S (nu_A v_A + nu_B v_B - nu_A nu_B S)/(2 nu_A nu_B v_A v_B)", zero_mod(dgam + S * (nuA * vA + nuB * vB - nuA * nuB * S) / (2 * nuA * nuB * vA * vB)))
dfnew = -1 - 2 * nuA * nuB * dgam  # f' = f_in + f_out - f - 2 nu_A nu_B gamma with f_in, f_out fixed
report(G, "df'/df = -1 - 2 nu_A nu_B dgamma/df = -(v_A - nu_B S)(v_B - nu_A S)/(v_A v_B)", zero_mod(dfnew + (vA - nuB * S) * (vB - nuA * S) / (vA * vB)))
report(G, "identity 3: df'/df = -v_A' v_B'/(v_A v_B)", zero_mod(dfnew + vA2 * vB2 / (vA * vB)))
report(G, "D preserves the constraints beta_i^2 = v_i^2 + f", zero_mod(D(REL[0])) and zero_mod(D(REL[1])))
report(G, "D holds f_in and f_out fixed (D f_in = D f_out = 0)", zero_mod(D(f_in)) and zero_mod(D(f_out)))
report(G, "df'/df from the geometric f' = |grad R|^2 in the new middle region agrees", zero_mod(D(f_new) - dfnew))
# chain from f to M at fixed R: f_k = k(R) - 2 M_k/R in every region
Phi = sp.Function("Phi")  # f' as a function of f at fixed f_in, f_out
Mnew_of_M = R / 2 * (k(R) - Phi(fR(Mmid)))
report(G, "dM'/dM at fixed R, M_in, M_out = df'/df (df_k = -(2/R) dM_k)", sp.simplify(sp.diff(Mnew_of_M, Mmid) - sp.Subs(sp.Derivative(Phi(x), x), x, fR(Mmid)).doit()) == 0)
report(G, "g' dM'/dM = -g", zero_mod(g_after * dfnew + g_before))
Rm, Mq = sp.symbols("R M", real=True)
gfun, gpfun, Mp_fun = sp.Function("g"), sp.Function("g'"), sp.Function("M'")
omega_new = {(0, 1): gpfun(Rm, Mq)}
pbc = pullback(omega_new, [Rm, Mq], [Rm, Mp_fun(Rm, Mq)], [Rm, Mq])
report(G, "crossing map (R, M) -> (R, M'(R, M)) pulls g' dR^dM' back to g' (dM'/dM)|_R dR^dM", same(pbc, {(0, 1): gpfun(Rm, Mp_fun(Rm, Mq)) * sp.diff(Mp_fun(Rm, Mq), Mq)}))

# B inside: rerun the chain with the material labels exchanged and test the fixed-label form g = 1/X_B - 1/X_A
swap = {vA: vB, vB: vA, bA: bB, bB: bA, nuA: nuB, nuB: nuA}
g_mat_before = 1 / X(vB, bB, f) - 1 / X(vA, bA, f)
vB2s, vA2s = vA2.subs(swap, simultaneous=True), vB2.subs(swap, simultaneous=True)  # inner shell is now B
bB2s, bA2s = bA2.subs(swap, simultaneous=True), bB2.subs(swap, simultaneous=True)
fns = f_new.subs(swap, simultaneous=True)
g_mat_after = 1 / X(vB2s, bB2s, fns) - 1 / X(vA2s, bA2s, fns)
dfs = dfnew.subs(swap, simultaneous=True)
report(G, "B inside (labels exchanged): S_B = -S, and still g' dM'/dM = -g for g = 1/X_B - 1/X_A", zero_mod(S.subs(swap, simultaneous=True) + S) and zero_mod(g_mat_after * dfs + g_mat_before))

# Ida & Nakao, Prog. Theor. Phys. 101, 989 (1999), Eq. (3.19): eps sqrt(radicand) = 2 nu v for each shell
f1, f2, f3 = f_in, f, f_out
IN = (nuA**2 + nuB**2) / 2 + (f1 + f3 - f2) / 2 + (nuA**2 - f1) * (nuB**2 - f3) / (2 * f2) + (2 * nuA * vA) * (2 * nuB * vB) / (2 * f2)
report(G, "Ida-Nakao radicands equal (2 nu_A v_A)^2 and (2 nu_B v_B)^2", zero_mod(nuA**4 - 2 * (f1 + f2) * nuA**2 + (f1 - f2) ** 2 - (2 * nuA * vA) ** 2) and zero_mod(nuB**4 - 2 * (f2 + f3) * nuB**2 + (f2 - f3) ** 2 - (2 * nuB * vB) ** 2))
report(G, "Ida-Nakao Eq. (3.19) equals f'", zero_mod(IN - f_new))

# ================================================================ 4. Section form, invariant area, and return map
G = "4 section"
EA_in = {(2,): 1}  # A inside: E_A = M_mid - M_in, E_B = M_out - M_mid
EB_in = {(2,): -1}
form_A = clean({K: wedge(EA_in, {(0,): 1}).get(K, 0) + wedge(EB_in, {(1,): 1}).get(K, 0) for K in [(0, 1), (0, 2), (1, 2)]})
report(G, "A inside: dE_A ^ dt_A + dE_B ^ dt_B = (dt_B - dt_A) ^ dM_mid = iota_V Omega", same(form_A, flux))
form_B = clean({K: wedge(EB_in, {(0,): 1}).get(K, 0) + wedge(EA_in, {(1,): 1}).get(K, 0) for K in [(0, 1), (0, 2), (1, 2)]})
report(G, "B inside: the energy-time form is -iota_V Omega", same(form_B, {K: -c for K, c in flux.items()}))
pa, pb_ = sp.symbols("a b", positive=True)  # head-on section: X_A = a > 0 > X_B = -b
gs = 1 / (-pb_) - 1 / pa
report(G, "head-on: X_A > 0 > X_B gives g < 0 and |g| = 1/X_A + 1/|X_B| (sum of transit times)", sp.ask(sp.Q.negative(gs), sp.Q.positive(pa) & sp.Q.positive(pb_)) and sp.simplify(sp.Abs(gs) - (1 / pa + 1 / pb_)) == 0)
sv, Rst = sp.symbols("s R_*", real=True)
uw = sp.Integral(sp.Abs(gfun(sv, Mq)), (sv, Rst, Rm))
du = pullback({(0,): sp.Integer(1)}, [sp.Symbol("u")], [uw], [Rm, Mq])
report(G, "weighted radius u = int_{R*}^R |g| ds: du ^ dM = |g| dR ^ dM", same(wedge(du, {(1,): 1}), {(0, 1): sp.Abs(gfun(Rm, Mq))}))
F1, F2 = sp.Function("F_1")(Rm, Mq), sp.Function("F_2")(Rm, Mq)
pbF = pullback({(0, 1): gfun(Rm, Mq)}, [Rm, Mq], [F1, F2], [Rm, Mq])
J = sp.Matrix([[sp.diff(F1, Rm), sp.diff(F1, Mq)], [sp.diff(F2, Rm), sp.diff(F2, Mq)]])
report(G, "F^*(g dR ^ dM) = g(F(x)) det DF(x) dR ^ dM", same(pbF, {(0, 1): gfun(F1, F2) * J.det()}))
# composition: flights multiply omega by +1, crossings by -1; the inner shell alternates, so a return from
# "A inside" to "A inside" has an even number n of crossings and multiplier (-1)^n = 1
nn = sp.Symbol("n", integer=True, nonnegative=True)
report(G, "A is inside after n crossings iff n is even, and then (-1)^n = 1", all((m % 2 == 0) == ((-1) ** m == 1) for m in range(12)) and sp.simplify((-1) ** (2 * nn)) == 1)
J1 = sp.Matrix(2, 2, sp.symbols("p0:4"))
J2 = sp.Matrix(2, 2, sp.symbols("q0:4"))
report(G, "pullbacks compose: det(J2 J1) = det J2 det J1, so multipliers multiply", sp.expand((J2 * J1).det() - J2.det() * J1.det()) == 0)
gx, gFx = sp.symbols("g_x g_Fx", negative=True)
detDF = sp.solve(sp.Eq(gFx * sp.Symbol("Delta"), gx), sp.Symbol("Delta"))[0]
report(G, "F^* omega = omega gives det DF(x) = g(x)/g(F(x)) > 0 (g < 0 at both ends)", sp.simplify(detDF - gx / gFx) == 0 and sp.ask(sp.Q.positive(detDF)))

# negative control: the reduction must reject a wrong step
control = not zero_mod(dgam - S * (nuA * vA + nuB * vB - nuA * nuB * S) / (2 * nuA * nuB * vA * vB))
report("control", "a sign-flipped dgamma/df is rejected", control)
print(f"{sum(RESULTS)}/{len(RESULTS)} steps pass")
print("ALL STEPS OF THE DERIVATION PASS SYMBOLICALLY" if all(RESULTS) else "SOME STEP FAILED")
sys.exit(0 if all(RESULTS) else 1)
