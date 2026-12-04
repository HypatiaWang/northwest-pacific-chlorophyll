"""Independent eleven-state mixed-layer implementation based on Kishi et al. (2007).

Concentrations are mmol m-3 (numerically equal to micromol L-1), time is days.
This pilot has a prescribed nutrient boundary and diagnostic chlorophyll operator.
"""

import math

import numpy as np
from numba import njit


STATE_NAMES = ("PS", "PL", "ZS", "ZL", "ZP", "NO3", "NH4", "PON", "DON", "Si", "Opal")
DIAG_NAMES = ("gpp_ps", "gpp_pl", "grazing_ps", "grazing_pl", "light_limitation",
              "nutrient_lim_ps", "nutrient_lim_pl", "respiration_ps", "respiration_pl",
              "mortality_ps", "mortality_pl", "excretion_ps", "excretion_pl",
              "net_growth_ps", "net_growth_pl", "net_n_exchange_export",
              "net_si_exchange_export")
CHLA_PER_N = (133.0 / 17.0) * 12.0 / 50.0
DEFAULT_VMAX_L = 0.8
DEFAULT_ECOLOGY = (0.4, 1.0, 3.0, 0.4)
# Gauss–Legendre nodes and weights mapped to the daylight interval [0, 1].
DAYLIGHT_NODES = (0.0198550717512319, 0.1016667612931866, 0.2372337950418355,
                  0.4082826787521751, 0.5917173212478249, 0.7627662049581645,
                  0.8983332387068134, 0.9801449282487681)
DAYLIGHT_WEIGHTS = (0.0506142681451881, 0.1111905172266872, 0.1568533229389437,
                    0.1813418916891810, 0.1813418916891810, 0.1568533229389437,
                    0.1111905172266872, 0.0506142681451881)
DAYLIGHT_SHAPE = tuple((math.pi / 2.0) * math.sin(math.pi * t) for t in DAYLIGHT_NODES)
# Gauss-Legendre nodes/weights on normalized depth [0, 1].
DEPTH_NODES = (0.0198550717512319, 0.1016667612931866, 0.2372337950418355,
               0.4082826787521751, 0.5917173212478249, 0.7627662049581645,
               0.8983332387068134, 0.9801449282487681)
DEPTH_WEIGHTS = DAYLIGHT_WEIGHTS


@njit
def ivlev(prey, predator, rate, q10):
    return rate * q10 * (-math.expm1(-1.4 * max(0.0, prey - 0.04))) * predator


@njit
def steele_depth_mean(surface_ratio, ext_depth):
    bottom_ratio = surface_ratio * math.exp(-ext_depth)
    return math.e * (math.exp(-bottom_ratio) - math.exp(-surface_ratio)) / ext_depth


@njit
def steele_depth_integral(surface_ratio, ext_depth):
    """Average Steele light response over a uniformly mixed water column."""
    total = 0.0
    for z, weight in zip(DEPTH_NODES, DEPTH_WEIGHTS):
        ratio = surface_ratio * math.exp(-ext_depth * z)
        total += weight * math.e * (math.exp(-ratio * math.exp(-ext_depth * (1.0 - z)))
                                    - math.exp(-ratio)) / ext_depth
    return total


@njit
def mixed_layer_light(par, daylight, ext_depth, diel_light, depth_resolved=False, kd_scale=1.0):
    surface_ratio = par / (daylight * 104.7)
    ext_depth = ext_depth * kd_scale
    if depth_resolved:
        average = 0.0
        if not diel_light:
            return daylight * steele_depth_integral(surface_ratio, ext_depth)
        for shape, weight in zip(DAYLIGHT_SHAPE, DAYLIGHT_WEIGHTS):
            average += weight * steele_depth_integral(surface_ratio * shape, ext_depth)
        return daylight * average
    if not diel_light:
        return daylight * steele_depth_mean(surface_ratio, ext_depth)
    # The half-sine keeps the same daily integrated surface PAR.
    average = 0.0
    for shape, weight in zip(DAYLIGHT_SHAPE, DAYLIGHT_WEIGHTS):
        average += weight * steele_depth_mean(surface_ratio * shape, ext_depth)
    return daylight * average


@njit
def rhs(state, forcing, vmax_l, exchange_days, diel_light=False, ecology=DEFAULT_ECOLOGY,
        depth_resolved=False, kd_scale=1.0):
    """Evaluate material fluxes and check the elemental accounting externally."""
    ps, pl, zs, zl, zp, nitrate, ammonium, pon, don, silicate, opal = state
    temp, depth, par, daylight, boundary_n, boundary_si = forcing[:6]
    vmax_s, k_no3_s, k_no3_l, gmax_s = ecology
    q10 = math.exp(0.0693 * temp)
    # Steele response averaged over a uniformly mixed layer and a day.
    ext_depth = (0.04 + 0.04 * (ps + pl)) * depth
    light = mixed_layer_light(par, daylight, ext_depth, diel_light, depth_resolved, kd_scale)

    inhibit = math.exp(-1.5 * ammonium)
    new_s = nitrate / (nitrate + k_no3_s) * inhibit
    reg_s = ammonium / (ammonium + 0.1)
    new_l = nitrate / (nitrate + k_no3_l) * inhibit
    reg_l = ammonium / (ammonium + 0.3)
    lim_s = new_s + reg_s
    lim_l = min(new_l + reg_l, (silicate / (silicate + 6.0)) / 2.0)
    g_s = vmax_s * q10 * light * lim_s * ps
    g_l = vmax_l * q10 * light * lim_l * pl
    # Positive respiration recycles N and Si. Allocate by N uptake partition.
    respiration = 0.03 * math.exp(0.0519 * temp)
    net_s, net_l = g_s - respiration * ps, g_l - respiration * pl
    s_new = new_s / (new_s + reg_s) if new_s + reg_s > 0 else 0.0
    l_new = new_l / (new_l + reg_l) if new_l + reg_l > 0 else 0.0
    ex_s, ex_l = .135 * g_s, .135 * g_l

    g_ps_zs = ivlev(ps, zs, gmax_s, q10)
    g_ps_zl = ivlev(ps, zl, .1, q10)
    g_pl_zl = ivlev(pl, zl, .4, q10)
    g_zs_zl = ivlev(zs, zl, .4, q10)
    g_pl_zp = ivlev(pl, zp, .2, q10) * math.exp(-4.605 * (zs + zl))
    g_zs_zp = ivlev(zs, zp, .2, q10) * math.exp(-3.01 * zl)
    g_zl_zp = ivlev(zl, zp, .2, q10)
    ing_s = g_ps_zs
    ing_l = g_ps_zl + g_pl_zl + g_zs_zl
    ing_p = g_pl_zp + g_zs_zp + g_zl_zp
    ing = ing_s + ing_l + ing_p
    mort_ps = .0585 * q10 * ps ** 2
    mort_pl = .029 * q10 * pl ** 2
    mort_zs = .0585 * q10 * zs ** 2
    mort_zl = .0585 * q10 * zl ** 2
    mort_zp = .0585 * q10 * zp ** 2
    mortalities = mort_ps + mort_pl + mort_zs + mort_zl + mort_zp

    nit = .03 * q10 * ammonium
    p2n, p2d = .1 * q10 * pon, .1 * q10 * pon
    d2n = .02 * q10 * don
    dissolution = .1 * q10 * opal
    sinking_n, sinking_si = 40 * pon / depth, 40 * opal / depth
    exchange_n = (boundary_n - nitrate) / exchange_days
    exchange_si = (boundary_si - silicate) / exchange_days
    diatom_grazing = g_pl_zl + g_pl_zp

    dy = np.empty(11)
    dy[0] = net_s - mort_ps - ex_s - g_ps_zs - g_ps_zl
    dy[1] = net_l - mort_pl - ex_l - diatom_grazing
    dy[2] = .3 * ing_s - g_zs_zl - g_zs_zp - mort_zs
    dy[3] = .3 * ing_l - g_zl_zp - mort_zl
    dy[4] = .3 * ing_p - mort_zp
    dy[5] = -net_s * s_new - net_l * l_new + nit + exchange_n
    dy[6] = -net_s * (1 - s_new) - net_l * (1 - l_new) - nit + p2n + d2n + .4 * ing
    dy[7] = mortalities + .3 * ing - p2n - p2d - sinking_n
    dy[8] = ex_s + ex_l + p2d - d2n
    dy[9] = -2.0 * (net_l - ex_l) + dissolution + exchange_si
    # In this explicit-silica box, silica ingested with diatoms is routed to opal.
    dy[10] = 2.0 * (mort_pl + diatom_grazing) - dissolution - sinking_si
    diag = np.array([g_s, g_l, g_ps_zs + g_ps_zl, diatom_grazing, light, lim_s, lim_l,
                     respiration * ps, respiration * pl, mort_ps, mort_pl, ex_s, ex_l,
                     net_s, net_l, exchange_n - sinking_n, exchange_si - sinking_si])
    return dy, diag


@njit
def mass(state):
    return np.array([state[:9].sum(), state[9] + state[10] + 2 * state[1]])


@njit
def advance(state, previous_depth, forcing, vmax_l, exchange_days, dt, diel_light=False, ecology=DEFAULT_ECOLOGY,
            depth_resolved=False, kd_scale=1.0):
    depth, n, si, days = forcing[1], forcing[4], forcing[5], forcing[6]
    if depth > previous_depth:
        if len(forcing) == 9:
            n, si = forcing[7], forcing[8]
        add = (depth - previous_depth) / depth
        state = state * (1 - add)
        state[5] += add * n
        state[9] += add * si
    first_mass = mass(state)
    mean = np.zeros(11)
    flux = np.zeros(len(DIAG_NAMES))
    min_state = np.min(state)
    steps = int(round(days / dt))
    for _ in range(steps):
        a, da = rhs(state, forcing, vmax_l, exchange_days, diel_light, ecology, depth_resolved, kd_scale)
        b, db = rhs(state + .5 * dt * a, forcing, vmax_l, exchange_days, diel_light, ecology, depth_resolved, kd_scale)
        c, dc = rhs(state + .5 * dt * b, forcing, vmax_l, exchange_days, diel_light, ecology, depth_resolved, kd_scale)
        d, dd = rhs(state + dt * c, forcing, vmax_l, exchange_days, diel_light, ecology, depth_resolved, kd_scale)
        updated = state + (dt / 6.0) * (a + 2*b + 2*c + d)
        mean += .5 * (state + updated)
        flux += (da + 2*db + 2*dc + dd) / 6.0
        state = updated
        min_state = min(min_state, np.min(state))
    residual = mass(state) - first_mass - dt * flux[-2:]
    return state, mean / steps, flux / steps, min_state, np.max(np.abs(residual))


@njit(nogil=True)
def integrate(driver, vmax_l, exchange_days=60.0, dt=.125, diel_light=False, ecology=DEFAULT_ECOLOGY,
              max_spinup_cycles=50, min_spinup_cycles=8, initial_biomass_scale=1.0,
              depth_resolved=False, kd_scale=1.0):
    """Repeat 2001 to set the initial state, then integrate the actual months."""
    state = np.array([.25, .2, .08, .08, .04, driver[0, 4], .12, .3, .4, driver[0, 5], .3])
    state[:5] *= initial_biomass_scale
    previous_depth = driver[11, 1]
    checks = np.zeros(4)
    for cycle in range(max_spinup_cycles):
        before = state.copy()
        for i in range(12):
            state, _, _, _, _ = advance(
                state, previous_depth, driver[i], vmax_l, exchange_days, dt, diel_light, ecology,
                depth_resolved, kd_scale
            )
            previous_depth = driver[i, 1]
        change = np.max(np.abs(state-before))
        checks[2], checks[3] = cycle + 1, change
        if cycle >= min_spinup_cycles - 1 and change < 1e-5:
            break
    state_means = np.empty((len(driver), 11))
    process_means = np.empty((len(driver), len(DIAG_NAMES)))
    checks[0] = 1e10
    for i, forcing in enumerate(driver):
        state, mean, diag, minimum, residual = advance(
            state, previous_depth, forcing, vmax_l, exchange_days, dt, diel_light, ecology,
            depth_resolved, kd_scale
        )
        previous_depth = forcing[1]
        checks[0] = min(checks[0], minimum)
        checks[1] = max(checks[1], residual)
        state_means[i], process_means[i] = mean, diag
    return state_means, process_means, checks
