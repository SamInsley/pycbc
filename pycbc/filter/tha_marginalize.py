"""
Runtime support for the 5-harmonic precessing-search marginalized-SNR
statistic (marginalizing over sky-orientation-like nuisance parameters
theta_jn, alpha0, psi, and analytically over distance and phase -- or,
as an alternative, taking the maximum-likelihood point estimate over
the (theta_jn, alpha0, psi) grid instead, with no distance/phase
marginalization and no grid-averaging penalty; see 'method' below).

This module intentionally has minimal dependencies (numpy/scipy only,
no lalsimulation) so it can be imported and called cheaply inside
pycbc_inspiral_tha's per-segment filtering loop.

Two kinds of per-template data are involved:

* PSD-independent (computed once, offline, by
  ``pycbc_make_tha_marginalization_grid`` / ``pycbc.waveform.tha_marg_grid``,
  which does need lalsimulation): the raw (unwhitened) harmonics
  ``h1_raw..h5_raw`` and the ``(n_grid, 5)`` coefficient matrices ``A``,
  ``B`` expressing the (theta_jn, alpha0) orientation grid's h+/hx
  exactly as linear combinations of the raw harmonics. These are valid
  for the template regardless of noise PSD and are loaded here via
  ``load_raw_grid_file``.

* PSD-dependent (cheap, recomputed here on the fly for whatever PSD the
  current segment actually has -- no lalsimulation involved, only 5x5
  linear algebra plus small matrix products): the actual orthonormal
  filters' projection coefficients ``Ep``/``Ec`` and self/cross powers
  ``hh_pp``/``hh_cc``/``hh_pc``, folded together with a psi quadrature
  into the final ``M``/``hh``/``ln_weight`` consumed by
  ``marginalize_segment``.

See THA_MARG_INFO.md for the full derivation and rationale.
"""
from pathlib import Path
import numpy as np
import scipy.special
from scipy.integrate import quad
from scipy.interpolate import RectBivariateSpline
from scipy.special import logsumexp
import h5py

D_LUMINOSITY_MAX = 1.5e4  # Mpc
CACHE_DIR = Path(__file__).parent / '.tha_lookup_table_cache'


def euclidean_distance_prior(d_luminosity):
    """Distance prior uniform in luminosity volume (Mpc^3)."""
    return 4 * np.pi * d_luminosity**2


class LookupTable:
    """
    Marginalize the likelihood over distance via a cached interpolation
    table. Ported from cogwheel's
    cogwheel.likelihood.marginalization.lookup_table.LookupTable,
    stripped of the utils.JSONMixin/numba/IPython dependencies pulled in
    by importing the full cogwheel package, and of the 'comoving'
    distance prior (not needed here).
    """
    REFERENCE_DISTANCE = 1.  # Mpc, luminosity distance at which h is defined.
    _Z0 = 10.
    _SIGMAS = 10.

    def __init__(self, d_luminosity_max=D_LUMINOSITY_MAX, shape=(256, 128)):
        self.d_luminosity_prior = euclidean_distance_prior
        self.d_luminosity_max = d_luminosity_max
        self.shape = shape

        self._inverse_volume = 1 / quad(self.d_luminosity_prior,
                                         0, self.d_luminosity_max)[0]

        x_arr = np.linspace(-self._SIGMAS, 0, shape[0])
        y_arr = np.linspace(self._compactify(-self._SIGMAS / self._Z0),
                             1 - 1e-8, shape[1])
        x_grid, y_grid = np.meshgrid(x_arr, y_arr, indexing='ij')

        dh_grid, hh_grid = self._get_dh_hh(x_grid, y_grid)
        table = self._get_table(dh_grid, hh_grid)
        self._interpolated_table = RectBivariateSpline(x_arr, y_arr, table)

    def _cache_key(self):
        return (f"{self.__class__.__name__}_{self.d_luminosity_max}_"
                f"{self.shape[0]}x{self.shape[1]}")

    def _get_table(self, dh_grid, hh_grid):
        CACHE_DIR.mkdir(exist_ok=True)
        cache_file = CACHE_DIR / f"{self._cache_key()}.npy"
        if cache_file.exists():
            return np.load(cache_file)
        table = np.vectorize(self._function)(dh_grid, hh_grid)
        np.save(cache_file, table)
        return table

    def __call__(self, d_h, h_h):
        """log(evidence) - d_h**2 / h_h / 2, evidence marginalized over distance."""
        return self._interpolated_table(*self._get_x_y(d_h, h_h), grid=False)[()]

    def _get_distance_bounds(self, d_h, h_h, sigmas=5.):
        u_peak = d_h / (self.REFERENCE_DISTANCE * h_h)
        delta_u = sigmas / np.sqrt(h_h)
        return np.array([self.REFERENCE_DISTANCE / (u_peak + delta_u),
                          self.REFERENCE_DISTANCE / (u_peak - delta_u)])

    def lnlike_marginalized(self, d_h, h_h):
        """d_h, h_h: inner products (d|h), (h|h) at REFERENCE_DISTANCE (scalars/arrays)."""
        return self(d_h, h_h) + d_h**2 / h_h / 2

    def _function(self, d_h, h_h):
        return np.log(quad(self._function_integrand, 0, self.d_luminosity_max,
                            args=(d_h, h_h),
                            points=self._get_distance_bounds(d_h, h_h))[0]
                       + 1e-100)

    def _function_integrand(self, d_luminosity, d_h, h_h):
        norm_h = np.sqrt(h_h)
        return (self.d_luminosity_prior(d_luminosity) * self._inverse_volume
                * np.exp(-(norm_h * self.REFERENCE_DISTANCE / d_luminosity
                           - d_h / norm_h)**2 / 2))

    def _get_x_y(self, d_h, h_h):
        norm_h = np.sqrt(h_h)
        overlap = d_h / norm_h
        x = np.log(norm_h / (self.d_luminosity_max
                              * (self._SIGMAS + np.abs(overlap))))
        y = self._compactify(overlap / self._Z0)
        return x, y

    def _get_dh_hh(self, x, y):
        overlap = self._uncompactify(y) * self._Z0
        norm_h = (np.exp(x) * self.d_luminosity_max
                  * (self._SIGMAS + np.abs(overlap)))
        d_h = overlap * norm_h
        h_h = norm_h**2
        return d_h, h_h

    @staticmethod
    def _compactify(value):
        return value / (1 + np.abs(value))

    @staticmethod
    def _uncompactify(value):
        return value / (1 - np.abs(value))


class LookupTableMarginalizedPhase22(LookupTable):
    """
    Like LookupTable but additionally marginalizes analytically over
    orbital phase for |m|=2-dominated radiation. d_h is the ABSOLUTE
    VALUE of the complex (d|h).
    """
    def _function_integrand(self, d_luminosity, d_h, h_h):
        return (super()._function_integrand(d_luminosity, d_h, h_h)
                * scipy.special.i0e(d_h * self.REFERENCE_DISTANCE / d_luminosity))


_LOOKUP_TABLE = None


def get_lookup_table():
    """Lazily construct (and cache) the module-level LookupTableMarginalizedPhase22."""
    global _LOOKUP_TABLE
    if _LOOKUP_TABLE is None:
        _LOOKUP_TABLE = LookupTableMarginalizedPhase22()
    return _LOOKUP_TABLE


def marginalize_segment(M, hh, ln_weight, z, method='max', lookup_table=None,
                        return_argmax=False):
    """
    Compute marg_lnl for a chunk of per-harmonic complex SNR values.

    Both methods marginalize (log-sum-exp, with the grid's quadrature
    weights) over the (theta_jn, alpha0, psi) orientation grid
    IDENTICALLY -- they differ only in how the per-grid-point
    log-likelihood-like quantity fed into that sum is computed:

    method='max' (default): at each grid point, the maximum-likelihood
        POINT ESTIMATE over distance and phase, ln L_max =
        |d_h|^2 / (2*h_h) -- i.e. no distance/phase marginalization.
        The grid itself is still marginalized over exactly as in
        method='marginalize'.

    method='marginalize': the original approach -- at each grid point,
        analytically marginalize over distance and phase (via
        `lookup_table`) instead of taking the point estimate. Generally
        gives smaller values than 'max' due to the extra "Occam factor"
        from this additional marginalization -- see THA_MARG_INFO.md.

    Parameters
    ----------
    M : (n_grid, 5) complex array
        Per-grid-point reconstruction coefficients (bank-time precomputed).
    hh : (n_grid,) float array
        Per-grid-point (h|h), independent of the data (bank-time precomputed).
    ln_weight : (n_grid,) float array
        Log of the (theta_jn, alpha0, psi) quadrature weights (shared
        across templates for a fixed grid). Used by BOTH methods.
    z : (5,) or (5, n_time) complex array
        snr_comp_1..5 at the sample(s) to evaluate.
    method : {'max', 'marginalize'}
    lookup_table : LookupTableMarginalizedPhase22, optional
        Only used by method='marginalize'. Defaults to the shared
        module-level instance.
    return_argmax : bool, optional
        If True, additionally return the per-sample best-fit grid point:
        the index (into the flattened (n_grid,) axis shared by M/hh/
        ln_weight) that maximizes the RAW per-grid-point ``lnl`` --
        deliberately NOT weighted by ln_weight, since the quadrature
        weight is a grid-density factor for the marginalization integral,
        not part of "which orientation best explains the data" (and in
        practice ln_weight is constant across the grid here anyway, so
        weighting it wouldn't change the argmax regardless) -- together
        with the ``dh`` and ``hh`` values at that point. Default False,
        which keeps the original return signature unchanged for existing
        callers.

    Returns
    -------
    marg_lnl : float or (n_time,) float array
    best_idx, best_dh, best_hh : only present if return_argmax=True
        best_idx : int or (n_time,) int array
            Index into the flattened grid of the point with the largest
            raw lnl, per time sample.
        best_dh : complex or (n_time,) complex array
            ``dh`` (= M @ z) at that point.
        best_hh : float or (n_time,) float array
            ``hh`` at that point.
    """
    z = np.asarray(z)
    scalar_input = (z.ndim == 1)
    if scalar_input:
        z = z[:, None]

    dh = M @ z  # (n_grid, n_time)

    if method == 'max':
        lnl = (np.abs(dh) ** 2) / (2. * hh[:, None])
    elif method == 'marginalize':
        lookup_table = lookup_table or get_lookup_table()
        lnl = lookup_table.lnlike_marginalized(np.abs(dh), hh[:, None])
    else:
        raise ValueError(
            "method must be 'max' or 'marginalize', got {!r}".format(method))

    result = logsumexp(ln_weight[:, None] + lnl, axis=0)

    if not return_argmax:
        return result[0] if scalar_input else result

    lnl_max = np.max(lnl, axis=0, keepdims=True)
    best_idx = np.argmax(lnl >= lnl_max * (1. - 1e-10), axis=0)  # (n_time,)
    n_time = dh.shape[1]
    best_dh = dh[best_idx, np.arange(n_time)]
    best_hh = hh[best_idx]

    if scalar_input:
        return result[0], int(best_idx[0]), best_dh[0], best_hh[0]
    return result, best_idx, best_dh, best_hh


def weighted_correlation(a, b, psd, df, kmin, kmax):
    """
    <a|b>_psd = 4*df*sum(conj(a)*b/psd), for raw (unwhitened) arrays a, b.
    Restricted to [kmin, kmax) to avoid dividing by psd==0 out of band
    (a, b are assumed already zero there, but 0/0 would still give NaN).
    """
    return 4. * df * np.sum(a[kmin:kmax].conj() * b[kmin:kmax] / psd[kmin:kmax])


def raw_gram_matrix(raws, psd, df, kmin, kmax):
    """5x5 Hermitian Gram matrix Graw[j,k] = <v_j|v_k>_psd
    = 4 df sum_f conj(v_j) v_k / psd, over [kmin, kmax).

    Same result as calling weighted_correlation for every (j, k) pair,
    but each harmonic is whitened (divided by sqrt(psd)) only once and
    the 15 sums are done as BLAS dot products (np.vdot conjugates its
    first argument), which is ~3x faster.
    """
    n = len(raws)
    isq = 1. / np.sqrt(psd[kmin:kmax])
    W = [np.asarray(r[kmin:kmax]) * isq for r in raws]
    G = np.zeros((n, n), dtype=np.complex128)
    for j in range(n):
        G[j, j] = 4. * df * np.vdot(W[j], W[j]).real
        for k in range(j + 1, n):
            val = 4. * df * np.vdot(W[j], W[k])
            G[j, k] = val
            G[k, j] = val.conjugate()
    return G


def derive_gram_schmidt_transform(Graw, rel_floor=1e-10):
    """
    Derive (T, sigma) such that, with ĥ_j = v_j/(asd*sigma_j),
    e_k = sum_j T[k,j] * ĥ_j reproduces exactly the same modified
    Gram-Schmidt procedure as pycbc.waveform.bank._PhenomTemplate's
    whiten_and_normalize()+orthogonalize() (first vector unmodified,
    sequential orthogonalize-then-renormalize), operating purely on the
    5x5 Gram matrix -- no frequency arrays, no lalsimulation.

    Weakly-precessing templates can have one or more of the 5 raw
    harmonics carry ~zero power under a given PSD (this is exactly why
    the search truncates them via num_comps in the first place; here we
    always keep all 5 slots, so the zero-power case must be handled
    explicitly rather than relying on truncation to avoid it). Any
    harmonic (or intermediate Gram-Schmidt residual) with norm below
    ``rel_floor`` times the largest one is treated as exactly zero
    (decoupled, contributing nothing) instead of raising a
    divide-by-zero.
    """
    n = Graw.shape[0]
    sigma = np.sqrt(np.abs(Graw.diagonal().real))
    tiny = sigma.max() * rel_floor if sigma.max() > 0 else 0.
    usable = sigma > tiny
    sigma_safe = np.where(usable, sigma, 1.)
    Gn = Graw / np.outer(sigma_safe, sigma_safe)
    Gn[~usable, :] = 0.
    Gn[:, ~usable] = 0.

    C = np.eye(n, dtype=np.complex128)  # C[j,:]: coeffs of "arrs[j]" in terms of ĥ_1..ĥ_n

    def gram_of(C):
        return C.conj() @ Gn @ C.T  # M[i,j] = <arrs[i]|arrs[j]>

    M = gram_of(C)
    for i in range(n):
        for j in range(i + 1, n):
            corr = M[i, j]
            C[j, :] = C[j, :] - corr * C[i, :]
        M = gram_of(C)
        for j in range(i + 1, n):
            norm = M[j, j].real
            if norm > tiny ** 2:
                C[j, :] = C[j, :] / norm ** 0.5
            else:
                C[j, :] = 0.
        M = gram_of(C)

    return C, sigma_safe  # T = C; sigma_safe never introduces a NaN downstream


def derive_ep_ec_hh(raws, A, B, psd, df, kmin, kmax):
    """
    Cheap re-derivation of Ep, Ec, hh_pp, hh_cc, hh_pc for an arbitrary
    PSD, from the PSD-independent raws/A/B (see
    pycbc.waveform.tha_marg_grid). No lalsimulation calls; only 5x5
    linear algebra plus (n_grid x 5) matrix products.
    """
    Graw = raw_gram_matrix(raws, psd, df, kmin, kmax)
    T, sigma = derive_gram_schmidt_transform(Graw)
    Gn = Graw / np.outer(sigma, sigma)

    M = (T.conj() @ Gn) * sigma[None, :]  # M[k,j] = <e_k|v_j>_psd

    Ep = A @ M.T
    Ec = B @ M.T

    hh_pp = np.einsum('ij,jk,ik->i', A.conj(), Graw, A).real
    hh_cc = np.einsum('ij,jk,ik->i', B.conj(), Graw, B).real
    hh_pc = np.einsum('ij,jk,ik->i', A.conj(), Graw, B)

    return Ep, Ec, hh_pp, hh_cc, hh_pc


def fold_psi(Ep, Ec, hh_pp, hh_cc, hh_pc, dpsi, weights_ta, n_psi):
    """
    Fold a psi quadrature (psi enters only via a real rotation of two
    already-computed complex numbers -- no new waveform generation) into
    the (theta_jn, alpha0) grid's Ep/Ec/hh, producing the combined
    (n_grid*n_psi, 5) M matrix, (n_grid*n_psi,) hh vector, and
    (n_grid*n_psi,) log-weight vector consumed by marginalize_segment.

    Returns
    -------
    M : (n_grid*n_psi, 5) complex array
    hh : (n_grid*n_psi,) float array
    ln_weight : (n_grid*n_psi,) float array
    psi_grid : (n_psi,) float array
        The psi values used to build the psi axis of M/hh/ln_weight (each
        (theta_jn, alpha0) grid point repeats this same psi_grid, in the
        same order, so a flattened index ``j`` decomposes as
        ``ta_idx, psi_idx = divmod(j, n_psi)``). Returned so callers can
        translate a flattened grid index (e.g. from
        marginalize_segment's return_argmax) back into a physical psi
        value.
    """
    psi_grid = (np.arange(n_psi) + 0.5) * (np.pi / n_psi)
    weight_psi = np.full(n_psi, 1. / n_psi)

    n_ta = Ep.shape[0]
    M = np.zeros((n_ta, n_psi, 5), dtype=np.complex128)
    hh = np.zeros((n_ta, n_psi))
    ln_weight = np.zeros((n_ta, n_psi))
    for p, psi in enumerate(psi_grid):
        delta = psi - dpsi
        c2, s2 = np.cos(2 * delta), np.sin(2 * delta)
        M[:, p, :] = c2[:, None] * Ep.conj() - s2[:, None] * Ec.conj()
        hh[:, p] = (c2 ** 2) * hh_pp - 2 * c2 * s2 * hh_pc.real + (s2 ** 2) * hh_cc
        ln_weight[:, p] = np.log(weights_ta) + np.log(weight_psi[p])

    return M.reshape(-1, 5), hh.reshape(-1), ln_weight.reshape(-1), psi_grid


def cap_to_quadrature_snr(marg_lnl, marg_snr, z, rtol=1e-4, atol=1e-4):
    """
    Cap marg_lnl at |z|^2/2 and marg_snr at |z|, where |z| is the
    quadrature sum of the per-harmonic SNRs z (shape (5, n_triggers)).

    For any correctly computed trigger these caps never bind: every grid
    point's ln L is at most |z|^2/2 (Cauchy-Schwarz in the orthonormal
    harmonic basis), the grid weights sum to one, so the log-sum-exp
    marg_lnl and the best point's SNR marg_snr cannot exceed them (the
    'marginalize' method only adds a non-positive distance/phase Occam
    term). A value above the cap therefore means the computation itself
    went wrong -- in O4a chunk 1 one faulty worker node occasionally
    returned a per-grid-point ln L exactly 4x too large. Capping keeps
    such a trigger (no job failure) at the largest value it could
    legitimately have had, instead of the corrupted one.

    rtol/atol absorb float32 rounding of the stored columns.

    Returns
    -------
    marg_lnl, marg_snr : arrays (copies, same dtype as the inputs)
    capped : bool array, True where either value was capped
    """
    z = np.asarray(z)
    z = z[:, None] if z.ndim == 1 else z
    quad_snr = np.sqrt(np.sum(np.abs(z) ** 2, axis=0))
    lnl_cap = 0.5 * quad_snr ** 2
    marg_lnl = np.array(marg_lnl, copy=True)
    marg_snr = np.array(marg_snr, copy=True)
    with np.errstate(invalid='ignore'):
        over_lnl = marg_lnl > lnl_cap * (1 + rtol) + atol
        over_snr = marg_snr > quad_snr * (1 + rtol) + atol
    marg_lnl[over_lnl] = lnl_cap[over_lnl]
    marg_snr[over_snr] = quad_snr[over_snr]
    return marg_lnl, marg_snr, over_lnl | over_snr


def marginalize_for_psd(template_grid, raws, psd, z, n_psi=16, method='max',
                        lookup_table=None, return_bestfit=False,
                        ep_ec_hh=None):
    """
    All-in-one per-segment call: given a template's PSD-independent grid
    data (as returned by one entry of ``load_raw_grid_file``, MINUS the
    raw harmonics -- see below), the raw harmonics themselves (obtained
    live, from the same waveform generation the ordinary matched-filter
    stage already performs -- see bank.py's whitening/orthogonalization
    step -- rather than from the (now-removed) 'raws' entry of the grid
    file), and the segment's actual PSD, cheaply re-derive the
    orientation/psi grid for that PSD and compute marg_lnl for the given
    snr_comp_1..5 sample(s).

    Parameters
    ----------
    template_grid : dict
        One value from the dict returned by ``load_raw_grid_file``, with
        keys 'A', 'B', 'dpsi', 'weights_ta', 'theta_grid', 'alpha_grid'
        -- NOT 'raws' (see raws below). The grid file no longer stores
        'raws' at all, to avoid the prohibitive per-template storage cost
        of the full raw harmonic frequency series (see THA_MARG_INFO.md).
    raws : list of 5 (n_freq,) complex arrays
        The raw (unwhitened, unnormalized) harmonic waveforms for this
        template, in reverse_flag-adjusted order -- obtained live from
        the SAME waveform generation already performed for ordinary
        matched filtering (bank.py's compute_waveform_five_comps,
        called before whitening/orthogonalization discards them), not
        from a separately stored/precomputed file. See
        bank.py's raw_comps caching for where these come from.
    psd : (n_freq,) float array
    z : (5,) or (5, n_time) complex array
        snr_comp_1..5.
    n_psi : int
        Psi quadrature resolution.
    method : {'max', 'marginalize'}
        See marginalize_segment.
    lookup_table : LookupTableMarginalizedPhase22, optional
        Only used by method='marginalize'.
    return_bestfit : bool, optional
        If True, additionally return the per-sample best-fit orientation
        point (theta, alpha, psi, snr, phase): the (theta_jn, alpha0,
        psi) grid point with the largest raw per-point log-likelihood
        (see marginalize_segment's return_argmax), plus the SNR and
        phase of the data projected onto that point's filter. Requires
        `template_grid` to include 'theta_grid'/'alpha_grid' (added by
        load_raw_grid_file). Default False, which keeps the original
        return signature unchanged for existing callers.

    Returns
    -------
    marg_lnl : float or (n_time,) float array
    theta, alpha, psi, snr, phase, ta_idx : only present if
        return_bestfit=True
        theta, alpha, psi, snr, phase: each a float, or (n_time,) float
        array matching marg_lnl's shape. `snr` is defined so the
        point-estimate log-likelihood at that grid point is snr**2 / 2
        (i.e. snr = |dh| / sqrt(hh), the usual matched-filter SNR
        convention). `phase` is angle(dh) -- the orbital/coalescence
        phase to pass as `phi0` to regenerate the actual best-fit
        waveform, e.g. PhenomXPTemplate.gen_harmonics_comp(theta, alpha,
        phase, psi, df, f_final).
        ta_idx: int or (n_time,) int array. The index into the
        (theta_jn, alpha0) axis (i.e. into template_grid['A']/['B']/
        ['dpsi']/['theta_grid']/['alpha_grid'], NOT the psi-folded flat
        grid) of the winning grid point. theta/alpha/psi are already a
        float (and, once round-tripped through a trigger file, typically
        float32) rendering of this point, but ta_idx is the *exact*,
        losslessly reconstructible identifier: it's what a caller (e.g.
        chisq.py's grid-point reconstruction) should save and use to
        re-index template_grid['A'][ta_idx]/['B'][ta_idx]/['dpsi'][ta_idx]
        directly, rather than trying to re-match a rounded theta/alpha
        value back to a row of theta_grid/alpha_grid. psi itself needs no
        such treatment -- it only ever enters downstream through a smooth
        cos(2*(psi-dpsi))/sin(2*(psi-dpsi)) rotation, so a float32 psi is
        fine to reuse directly.

    Other Parameters
    ----------------
    ep_ec_hh : tuple, optional
        The (Ep, Ec, hh_pp, hh_cc, hh_pc) result of derive_ep_ec_hh for
        exactly this template_grid, raws and psd. Pass it when the caller
        already has it (pycbc_inspiral_tha computes it once per template
        and segment and also gives it to the power chisq), to avoid
        building the Gram matrix twice. If None (default) it is computed
        here.
    """
    if ep_ec_hh is None:
        ep_ec_hh = derive_ep_ec_hh(
            raws, template_grid['A'], template_grid['B'], psd,
            template_grid['df'], template_grid['kmin'], template_grid['kmax'])
    Ep, Ec, hh_pp, hh_cc, hh_pc = ep_ec_hh
    M, hh, ln_weight, psi_grid = fold_psi(
        Ep, Ec, hh_pp, hh_cc, hh_pc,
        template_grid['dpsi'], template_grid['weights_ta'], n_psi)

    if not return_bestfit:
        return marginalize_segment(M, hh, ln_weight, z, method=method,
                                   lookup_table=lookup_table)

    marg_lnl, best_idx, best_dh, best_hh = marginalize_segment(
        M, hh, ln_weight, z, method=method, lookup_table=lookup_table,
        return_argmax=True)

    theta_grid = template_grid['theta_grid']
    alpha_grid = template_grid['alpha_grid']
    ta_idx, psi_idx = np.divmod(best_idx, n_psi)

    theta = theta_grid[ta_idx]
    alpha = alpha_grid[ta_idx]
    psi = psi_grid[psi_idx]
    snr = np.abs(best_dh) / np.sqrt(best_hh)
    phase = np.angle(best_dh)

    return marg_lnl, theta, alpha, psi, snr, phase, ta_idx


def load_raw_grid_file(path):
    """
    Load an auxiliary per-template PSD-independent grid file (as written
    by ``pycbc_make_tha_marginalization_grid`` /
    ``pycbc.waveform.tha_marg_grid.build_raw_grid_file``).

    Returns
    -------
    grid_by_hash : dict
        Maps int(template_hash) -> dict with keys 'A', 'B'
        ((n_grid, 5) complex arrays), 'dpsi' ((n_grid,) float array),
        'weights_ta' ((n_grid,) float array), 'df', 'kmin', 'kmax'
        (shared metadata, duplicated per template for convenience), and
        'theta_grid', 'alpha_grid' ((n_grid,) float arrays -- the same
        array objects shared by reference across every template, not
        copied per template; needed to translate a flattened grid index,
        as returned by marginalize_for_psd(..., return_bestfit=True),
        back into physical (theta_jn, alpha0) values).
        Does NOT include 'raws' -- the raw harmonics are obtained live,
        at actual filtering time, from bank.py's own already-cached
        template.h1..h5 (see marginalize_for_psd's raws argument and
        pycbc_inspiral_tha's template_triggers), rather than being
        precomputed and stored here, since storing the full-resolution
        raw harmonic frequency series per template was the dominant
        (>99%) contributor to grid file size for a full bank.
    """
    grid_by_hash = {}
    with h5py.File(path, 'r') as f:
        df = float(f.attrs['df'])
        kmin = int(f.attrs['kmin'])
        kmax = int(f.attrs['kmax'])
        # theta_grid/alpha_grid/weights_ta are not template-dependent --
        # stored as file-level attrs rather than datasets (see
        # pycbc_make_tha_marginalization_grid).
        theta_grid = np.asarray(f.attrs['theta_grid'])
        alpha_grid = np.asarray(f.attrs['alpha_grid'])
        weights_ta = np.asarray(f.attrs['weights_ta'])
        template_hash = f['template_hash'][:]
        A_all = f['A'][:]            # (n_templates, n_grid, 5) complex
        B_all = f['B'][:]
        beta_all = f['beta'][:]      # (n_templates,) float

        for i, h in enumerate(template_hash):
            dpsi = _dpsi_grid(theta_grid, alpha_grid, beta_all[i])
            grid_by_hash[int(h)] = dict(
                A=A_all[i], B=B_all[i], dpsi=dpsi, weights_ta=weights_ta,
                df=df, kmin=kmin, kmax=kmax,
                theta_grid=theta_grid, alpha_grid=alpha_grid)
    return grid_by_hash


def load_raw_grid_file_attrs(path):
    """
    Read just the generation-provenance attrs of a marginalization grid
    file (see pycbc_make_tha_marginalization_grid), without loading any
    of the (potentially large) per-template datasets. Used by
    pycbc_inspiral_tha to check the grid file's generation options
    (sample_rate, delta_f/df, low_frequency_cutoff, interp) match this
    run's before using it.
    """
    with h5py.File(path, 'r') as f:
        return dict(f.attrs)


def _dpsi_grid(theta_grid, alpha_grid, beta):
    """Vectorized-by-loop wrapper around pycbc.waveform.bank._dpsi."""
    from pycbc.waveform.bank import _dpsi
    return np.array([_dpsi(t, a, beta) for t, a in zip(theta_grid, alpha_grid)])