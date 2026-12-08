"""Regression tests for LinearMixedModel.robust_est (Guan et al. 2025, Table 1)."""
import numpy as np

from snipar.gtarray import gtarray
from snipar.slmm import LinearMixedModel

F = 0.4


def _simulate(groups, n_snps, alpha_m=0.3, alpha_p=0.0, delta=0.0, seed=0):
    """groups: dict of group name -> number of individuals; returns (model, G, G_sib)."""
    rng = np.random.default_rng(seed)
    order = [(name, sz) for name, sz in groups.items() if sz > 0]
    labels = np.concatenate([[name] * sz for name, sz in order])
    n = labels.size
    gp = rng.binomial(2, F, (n, n_snps)).astype(float)
    gm = rng.binomial(2, F, (n, n_snps)).astype(float)
    tp = rng.binomial(1, gp / 2)
    tm = rng.binomial(1, gm / 2)
    g = tp + tm
    # proband, paternal, maternal columns; the missing parent is imputed as t_other + f
    gts = np.stack([g, gp, gm], axis=1)
    pat, mat = labels == 'pat', labels == 'mat'
    gts[pat, 2, :] = tm[pat] + F        # father observed, mother imputed
    gts[mat, 1, :] = tp[mat] + F        # mother observed, father imputed
    sib = np.stack([g, gp + gm], axis=1)
    num_obs = np.where(labels == 'both', 4., 3.)[:, None] * np.ones((1, n_snps))
    par_status = np.zeros((n, 2))
    par_status[pat, 1] = 2
    par_status[mat, 0] = 2
    par_status[labels == 'one'] = 1
    ids = np.array([f'i{i}' for i in range(n)])
    sid = np.array([f's{j}' for j in range(n_snps)])
    G = gtarray(gts, ids, sid=sid, par_status=par_status, num_obs_par_al=num_obs)
    G_sib = gtarray(sib, ids, sid=sid)
    ys = [delta * g[:, j] + alpha_p * gp[:, j] + alpha_m * gm[:, j] + rng.standard_normal(n)
          for j in range(n_snps)]
    return ys, G, G_sib, labels


def _fit(ys, G, G_sib):
    out = []
    for j, y in enumerate(ys):
        model = LinearMixedModel(y, [], varcomps=[1.0])
        sl = lambda a: gtarray(a.gts[:, :, j:j + 1].data if a.ndim == 3 else a.gts[:, :, j:j + 1].data,
                               a.ids, sid=a.sid[j:j + 1], par_status=a.par_status,
                               num_obs_par_al=None if a.num_obs_par_al is None else a.num_obs_par_al[:, j:j + 1])
        est, cov, se = model.robust_est(sl(G), sl(G_sib))
        out.append((est[0, 0], se[0, 0]))
    return np.array(out)


def test_father_child_group_estimates_direct_effect_not_maternal_nontransmitted():
    # father-child pairs only; true delta = 0 and the maternal non-transmitted coefficient 0.3
    ys, G, G_sib, _ = _simulate({'pat': 20000}, n_snps=4, seed=1)
    res = _fit(ys, G, G_sib)
    assert np.isfinite(res).all()
    # snipar's coef[g] alone would be about delta + alpha_m = 0.3
    assert abs(res[:, 0].mean()) < 0.03, res[:, 0]


def test_snp_with_empty_group_is_estimated():
    # SNP 0 has all four groups; for SNP 1 the maternal and ONE groups are empty
    sizes = {'both': 8000, 'one': 8000, 'pat': 8000, 'mat': 8000}
    ys, G, G_sib, labels = _simulate(sizes, n_snps=2, seed=2)
    G.num_obs_par_al[(labels == 'mat') | (labels == 'one'), 1] = np.nan
    res = _fit(ys, G, G_sib)
    assert np.isfinite(res).all()
    assert (res[:, 1] > 0).all()
    assert abs(res[0, 0]) < 0.06 and abs(res[1, 0]) < 0.08, res
    # fewer groups -> larger standard error
    assert res[1, 1] > res[0, 1]


def test_four_groups_meta_analysis_is_unbiased():
    sizes = {'both': 8000, 'one': 8000, 'pat': 8000, 'mat': 8000}
    ys, G, G_sib, _ = _simulate(sizes, n_snps=6, seed=3)
    res = _fit(ys, G, G_sib)
    # the old coef[g] estimate pulled the meta-analysis to about 0.07
    assert abs(res[:, 0].mean()) < 0.035, res[:, 0]
