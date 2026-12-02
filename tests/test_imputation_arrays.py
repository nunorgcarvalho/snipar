"""Tests of the in-memory imputation interface (snipar.imputation.arrays).

Most tests simulate families inside the test, with known IBD and known parents, so that the imputation
can be scored against the truth. One test checks that the array path reproduces the file pipeline's
internals on snipar's bundled test data.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pysnptools")

from snipar.config import nan_integer
from snipar.imputation.arrays import (ibd_dict_from_segments, impute_arrays, infer_ibd_arrays,
                                      sibpairs_from_sibships, sibships_from_arrays)

TEST_DATA = Path(__file__).resolve().parent.parent / "snipar" / "tests" / "test_data"


def simulate(seed=1, m=2000, n_sibfam=150, n_pofam=100):
    """Simulate two-sibling families and one-parent-one-child families on a 100 cM chromosome.

    In the one-parent families the father is genotyped and the mother is imputed. Returns a dict with
    genotypes, labels, true IBD segments and the true expected parent for each family.
    """
    rng = np.random.default_rng(seed)
    pos = (np.arange(m) + 1) * 1000
    cm = np.linspace(0.0, 100.0, m)
    freq = rng.uniform(0.05, 0.95, m)

    def gamete(h):
        cuts = np.sort(rng.uniform(0, 100, rng.poisson(1.0)))
        start = rng.integers(2)
        origin = ((start + np.searchsorted(cuts, cm)) % 2).astype(np.int8)
        return h[origin, np.arange(m)], origin

    rows_hap, ids, father, mother, fids = [], [], [], [], []
    truth, ibd_segs = [], []
    for f in range(n_sibfam + n_pofam):
        pa = (rng.random((2, m)) < freq).astype(np.int8)
        ma = (rng.random((2, m)) < freq).astype(np.int8)
        fid = f"F{f}"
        nkid = 2 if f < n_sibfam else 1
        kids = []
        for k in range(nkid):
            hp, op = gamete(pa)
            hm, om = gamete(ma)
            kids.append((f"{fid}_c{k}", np.stack([hp, hm], axis=1), op, om))
        for name, hap, _, _ in kids:
            ids.append(name)
            rows_hap.append(hap)
            father.append(f"{fid}_p")
            mother.append(f"{fid}_m")
            fids.append(fid)
        if nkid == 2:
            state = (kids[0][2] == kids[1][2]).astype(int) + (kids[0][3] == kids[1][3]).astype(int)
            brk = np.flatnonzero(np.diff(state)) + 1
            for s, e in zip(np.r_[0, brk], np.r_[brk - 1, m - 1]):
                ibd_segs.append((kids[0][0], kids[1][0], int(pos[s]), int(pos[e]), int(state[s])))
            truth.append((pa.sum(0) + ma.sum(0)) / 2.0)
        else:
            # the father is genotyped and the mother is not: the target is the mother
            ids.append(f"{fid}_p")
            rows_hap.append(pa.T.copy())
            father.append("0")
            mother.append("0")
            fids.append(fid + "_p")
            truth.append(ma.sum(0).astype(float))
    phased = np.stack(rows_hap).astype(np.int8)
    return {"phased": phased, "unphased": phased.sum(2).astype(np.int8), "iid": np.array(ids),
            "father": np.array(father), "mother": np.array(mother), "fid": np.array(fids), "pos": pos,
            "cm": cm, "freq": freq, "ibd_segs": ibd_segs, "truth": np.stack(truth),
            "n_sibfam": n_sibfam, "n_pofam": n_pofam}


@pytest.fixture(scope="module")
def sim():
    return simulate()


def seg_arrays(segs):
    cols = list(zip(*segs))
    return cols[0], cols[1], np.array(cols[2]), np.array(cols[3]), np.array(cols[4])


def corr_with_truth(sim, res):
    """Correlation of the imputed value with the true expected parent, over the imputed families."""
    order = {f"F{f}": f for f in range(sim["n_sibfam"] + sim["n_pofam"])}
    fams = [order[x.replace("_p", "")] for x in res["families"]]
    truth = sim["truth"][fams]
    ok = ~np.isnan(res["imputed_par_gts"])
    return np.corrcoef(res["imputed_par_gts"][ok], truth[ok])[0, 1], ok.mean()


def run(sim, phased, **kw):
    ibd = ibd_dict_from_segments(*seg_arrays(sim["ibd_segs"]))
    kw.setdefault("threads", 2)
    return impute_arrays(sim["unphased"], sim["iid"], sim["father"], sim["mother"], ibd, sim["pos"],
                         phased=sim["phased"] if phased else None, freqs=sim["unphased"].mean(0) / 2.0,
                         fid=sim["fid"], **kw)


# ---------------------------------------------------------------------------------------------
# accuracy on simulated families (the in-memory probe)
# ---------------------------------------------------------------------------------------------
def test_accuracy_unphased(sim):
    res = run(sim, phased=False)
    r, nonnan = corr_with_truth(sim, res)
    print(f"unphased r = {r:.4f}")
    assert res["imputed_par_gts"].shape == (sim["n_sibfam"] + sim["n_pofam"], 2000)
    assert nonnan == 1.0
    assert 0.0 <= np.nanmin(res["imputed_par_gts"]) and np.nanmax(res["imputed_par_gts"]) <= 2.0
    assert r == pytest.approx(0.880, abs=0.005)


def test_accuracy_phased(sim):
    res = run(sim, phased=True)
    r, nonnan = corr_with_truth(sim, res)
    print(f"phased r = {r:.4f}")
    assert nonnan == 1.0
    assert r == pytest.approx(0.898, abs=0.005)


@pytest.mark.parametrize("phased", [False, True], ids=["unphased", "phased"])
def test_blocks_do_not_change_the_result(sim, phased):
    # One thread: the core's per-SNP counters behind ratio_ibd0 are incremented without a lock inside its
    # parallel loop, so that diagnostic (not the imputed values) varies slightly between multi-threaded runs.
    whole = run(sim, phased=phased, threads=1)
    blocked = run(sim, phased=phased, threads=1, block_snps=300)
    np.testing.assert_array_equal(whole["imputed_par_gts"], blocked["imputed_par_gts"])
    np.testing.assert_array_equal(whole["num_observed_parental_alleles"], blocked["num_observed_parental_alleles"])
    for key in ("ratio_ibd0", "mendelian_error_ratio", "sib_ratio_backup", "parent_ratio_backup"):
        np.testing.assert_allclose(whole[key], blocked[key], rtol=1e-6)


@pytest.mark.parametrize("phased", [False, True], ids=["unphased", "phased"])
def test_threads_do_not_change_the_imputed_values(sim, phased):
    one = run(sim, phased=phased, threads=1)
    two = run(sim, phased=phased, threads=2, block_snps=500)
    np.testing.assert_array_equal(one["imputed_par_gts"], two["imputed_par_gts"])


def test_phased_result_depends_on_half_window(sim):
    """The blocked comparison above is meaningful only if the phased result is sensitive to the window."""
    whole = run(sim, phased=True)
    small = run(sim, phased=True, half_window=10)
    assert not np.array_equal(whole["imputed_par_gts"], small["imputed_par_gts"])
    # blocks with a matching overlap (taken from half_window) still agree exactly
    blocked = run(sim, phased=True, half_window=10, block_snps=300)
    np.testing.assert_array_equal(blocked["imputed_par_gts"], small["imputed_par_gts"])


def test_outputs_and_family_structure(sim):
    res = run(sim, phased=False)
    n_fam = sim["n_sibfam"] + sim["n_pofam"]
    assert res["families"].shape == (n_fam,)
    assert res["parental_status"].shape == (n_fam, 3)
    assert res["parental_status"][:, 2].sum() == sim["n_pofam"]  # single_parent
    assert res["parental_status"][:, 0].sum() == sim["n_pofam"]  # the father is the genotyped parent
    assert sum(len(o) for o in res["offspring"]) == 2 * sim["n_sibfam"] + sim["n_pofam"]
    for k, status in enumerate(res["parental_status"]):
        if status[2]:
            assert res["parent"][k] >= 0
            assert sim["iid"][res["parent"][k]].endswith("_p")
        else:
            assert res["parent"][k] == -1
    for key in ("ratio_ibd0", "mendelian_error_ratio", "estimated_genotyping_error"):
        assert res[key].shape == (2000,)
    assert res["num_observed_parental_alleles"].dtype == np.float16


def test_missing_genotypes_and_float_input(sim):
    """NaN in a float array and nan_integer in an int8 array are the same missing call."""
    rng = np.random.default_rng(0)
    miss = rng.random(sim["unphased"].shape) < 0.01
    as_int = np.where(miss, nan_integer, sim["unphased"]).astype(np.int8)
    as_float = np.where(miss, np.nan, sim["unphased"]).astype(np.float64)
    kw = dict(ibd=ibd_dict_from_segments(*seg_arrays(sim["ibd_segs"])), pos=sim["pos"], freqs=sim["freq"],
              fid=sim["fid"], threads=2)
    a = impute_arrays(as_int, sim["iid"], sim["father"], sim["mother"], **kw)
    b = impute_arrays(as_float, sim["iid"], sim["father"], sim["mother"], **kw)
    np.testing.assert_array_equal(a["imputed_par_gts"], b["imputed_par_gts"])
    complete = impute_arrays(sim["unphased"], sim["iid"], sim["father"], sim["mother"], **kw)
    r_miss, _ = corr_with_truth(sim, a)
    r_full, _ = corr_with_truth(sim, complete)
    assert r_miss > r_full - 0.05


def test_ibd_as_segment_tuple_and_input_validation(sim):
    segs = seg_arrays(sim["ibd_segs"])
    kw = dict(pos=sim["pos"], freqs=sim["freq"], fid=sim["fid"], threads=1, block_snps=500)
    a = impute_arrays(sim["unphased"], sim["iid"], sim["father"], sim["mother"], segs, **kw)
    b = impute_arrays(sim["unphased"], sim["iid"], sim["father"], sim["mother"],
                      ibd_dict_from_segments(*segs), **kw)
    np.testing.assert_array_equal(a["imputed_par_gts"], b["imputed_par_gts"])
    # bytes keys would silently find no segments in the core
    bad = {(k[0].encode(), k[1].encode()): v for k, v in ibd_dict_from_segments(*segs).items()}
    with pytest.raises(TypeError):
        impute_arrays(sim["unphased"], sim["iid"], sim["father"], sim["mother"], bad, **kw)
    with pytest.raises(ValueError, match="IBD segments are required"):
        impute_arrays(sim["unphased"], sim["iid"], sim["father"], sim["mother"], {}, **kw)
    with pytest.raises(ValueError):
        impute_arrays(sim["unphased"], sim["iid"][:-1], sim["father"], sim["mother"], {}, **kw)


def test_per_individual_frequencies_match_the_broadcast_vector(sim):
    n, m = sim["unphased"].shape
    full = np.ascontiguousarray(np.broadcast_to(sim["freq"], (n, m)))
    kw = dict(ibd=ibd_dict_from_segments(*seg_arrays(sim["ibd_segs"])), pos=sim["pos"], fid=sim["fid"], threads=1,
              block_snps=700)
    a = impute_arrays(sim["unphased"], sim["iid"], sim["father"], sim["mother"], freqs=sim["freq"], **kw)
    b = impute_arrays(sim["unphased"], sim["iid"], sim["father"], sim["mother"], freqs=full, **kw)
    np.testing.assert_array_equal(a["imputed_par_gts"], b["imputed_par_gts"])


def test_default_frequencies_are_the_sample_frequencies(sim):
    kw = dict(ibd=ibd_dict_from_segments(*seg_arrays(sim["ibd_segs"])), pos=sim["pos"], fid=sim["fid"], threads=1)
    a = impute_arrays(sim["unphased"], sim["iid"], sim["father"], sim["mother"], **kw)
    b = impute_arrays(sim["unphased"], sim["iid"], sim["father"], sim["mother"],
                      freqs=sim["unphased"].mean(0) / 2.0, **kw)
    np.testing.assert_array_equal(a["imputed_par_gts"], b["imputed_par_gts"])


def test_phased_input_only(sim):
    """Unphased genotypes are derived from the haplotypes when only phased is given."""
    ibd = ibd_dict_from_segments(*seg_arrays(sim["ibd_segs"]))
    kw = dict(ibd=ibd, pos=sim["pos"], freqs=sim["freq"], fid=sim["fid"], threads=1)
    a = impute_arrays(None, sim["iid"], sim["father"], sim["mother"], phased=sim["phased"], **kw)
    b = impute_arrays(sim["unphased"], sim["iid"], sim["father"], sim["mother"], phased=sim["phased"], **kw)
    np.testing.assert_array_equal(a["imputed_par_gts"], b["imputed_par_gts"])


# ---------------------------------------------------------------------------------------------
# IBD inference
# ---------------------------------------------------------------------------------------------
def test_infer_ibd_arrays_agrees_with_true_ibd(sim):
    n_sib = sim["n_sibfam"]
    pairs = np.array([[2 * f, 2 * f + 1] for f in range(n_sib)])
    # the first 2 * n_sib rows are the sibling pairs, in order
    assert all(sim["iid"][2 * f].endswith("_c0") and sim["iid"][2 * f + 1].endswith("_c1") for f in range(n_sib))
    res = infer_ibd_arrays(sim["unphased"], pairs, sim["cm"], sim["pos"], seed=1, threads=2, iid=sim["iid"])
    assert res["snps"].shape == (2000,)
    assert set(np.unique(res["state"])) <= {0, 1, 2}
    m = 2000
    inferred = np.zeros((n_sib, m), dtype=np.int8)
    for p, s, e, k in zip(res["pair"], res["start_snp"], res["end_snp"], res["state"]):
        inferred[p, s:e + 1] = k
    truth = np.zeros_like(inferred)
    for a, b, s, e, k in sim["ibd_segs"]:
        f = int(a.split("_")[0][1:])
        truth[f, (sim["pos"] >= s) & (sim["pos"] <= e)] = k
    agreement = (inferred == truth).mean()
    print(f"IBD agreement = {agreement:.4f}")
    assert agreement > 0.97
    assert res["id1"][0] == sim["iid"][pairs[res["pair"][0], 0]]


def test_inferred_ibd_feeds_the_imputation(sim):
    n_sib = sim["n_sibfam"]
    pairs = np.array([[2 * f, 2 * f + 1] for f in range(n_sib)])
    res = infer_ibd_arrays(sim["unphased"], pairs, sim["cm"], sim["pos"], seed=1, threads=2, iid=sim["iid"])
    ibd = ibd_dict_from_segments(res["id1"], res["id2"], res["start_bp"], res["end_bp"], res["state"])
    out = impute_arrays(sim["unphased"], sim["iid"], sim["father"], sim["mother"], ibd, sim["pos"],
                        freqs=sim["freq"], fid=sim["fid"], threads=2)
    r, _ = corr_with_truth(sim, out)
    print(f"r with inferred IBD = {r:.4f}")
    assert r > 0.85


def test_infer_ibd_arrays_filters_snps_and_validates(sim):
    n_sib = sim["n_sibfam"]
    pairs = np.array([[2 * f, 2 * f + 1] for f in range(n_sib)])
    freq = sim["freq"].copy()
    freq[:100] = 0.0  # no variation: filtered by the MAF threshold
    res = infer_ibd_arrays(sim["unphased"], pairs, sim["cm"], sim["pos"], freqs=freq, ld_weights=False, threads=1)
    assert not np.isin(np.arange(100), res["snps"]).any()
    assert res["start_snp"].min() >= 100
    with pytest.raises(ValueError):
        infer_ibd_arrays(sim["unphased"], pairs, sim["cm"][::-1], sim["pos"])
    with pytest.raises(ValueError):
        infer_ibd_arrays(sim["unphased"], pairs[:0], sim["cm"], sim["pos"])


# ---------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------
def test_ibd_dict_from_segments_types_and_order():
    d = ibd_dict_from_segments(np.array(["a", "a", "b"]), np.array(["b", "b", "c"]), [300, 100, 10], [399, 199, 20],
                               [2, 1, 0])
    assert d == {("a", "b"): [100, 199, 1, 300, 399, 2], ("b", "c"): [10, 20, 0]}
    assert all(isinstance(x, str) for key in d for x in key)
    # bytes and integer labels become str
    d = ibd_dict_from_segments([b"a", b"a"], [b"b", b"b"], [1, 5], [4, 9], [0, 2])
    assert list(d) == [("a", "b")]
    assert ibd_dict_from_segments([], [], [], [], []) == {}
    with pytest.raises(ValueError):
        ibd_dict_from_segments(["a"], ["b"], [1], [2], [3])


def test_sibships_from_arrays():
    iid = ["k1", "k2", "k3", "k4", "k5", "k6", "p5", "x1", "x2"]
    father = ["f1", "f1", "f2", "f3", "p5", "f6", "0", "0", "0"]
    mother = ["m1", "m1", "m2", "m3", "m5", "m6", "0", "0", "0"]
    # k5's father p5 is genotyped; x1 and x2 have no parents in the pedigree
    sib = sibships_from_arrays(iid, father, mother, fid=["A", "A", "B", "C", "D", "E", "D_", "X", "X"])
    by_fid = {f.decode(): s for f, s in zip(sib["FID"], sib.itertuples())}
    assert sorted(by_fid) == ["A", "D"]  # B, C, E: one offspring and no genotyped parent; x1, x2: unknown parents
    assert by_fid["A"].IID == [b"k1", b"k2"] and by_fid["A"].sib_count == 2 and not by_fid["A"].single_parent
    assert by_fid["D"].single_parent and by_fid["D"].has_father and not by_fid["D"].has_mother
    assert isinstance(by_fid["A"].FATHER_ID, bytes)
    # a family with both parents genotyped is skipped
    sib = sibships_from_arrays(["c", "f", "m"], ["f", "0", "0"], ["m", "0", "0"])
    assert sib.empty
    # genotyped mask: an ungenotyped sibling does not count
    sib = sibships_from_arrays(["a", "b"], ["f", "f"], ["m", "m"], genotyped=[True, False])
    assert sib.empty
    with pytest.raises(ValueError):
        sibships_from_arrays(["a", "a"], ["f", "f"], ["m", "m"])


def test_sibpairs_from_sibships():
    iid = np.array(["s1", "s2", "s3", "o", "t1", "t2"])
    father = np.array(["f", "f", "f", "g", "h", "h"])
    mother = np.array(["m", "m", "m", "n", "i", "i"])
    sib = sibships_from_arrays(iid, father, mother)
    pairs = sibpairs_from_sibships(sib, iid)
    assert pairs.shape == (4, 2)  # three siblings give three pairs, plus one pair of the second family
    assert {tuple(sorted(p)) for p in pairs.tolist()} == {(0, 1), (0, 2), (1, 2), (4, 5)}


# ---------------------------------------------------------------------------------------------
# agreement with the file pipeline's own steps on bundled test data
# ---------------------------------------------------------------------------------------------
def test_matches_the_file_pipeline_internals():
    from snipar.imputation.impute_from_sibs import impute
    from snipar.imputation.preprocess_data import prepare_data, prepare_gts

    bed = str(TEST_DATA / "sample_reduced1")
    pedigree = pd.read_csv(TEST_DATA / "sample.ped", sep=r"\s+", dtype=str)
    sibships, ibd, bim, chromosomes, ped_ids, pedigree_output = prepare_data(
        pedigree, None, bed, str(TEST_DATA / "sample.our"), False)
    nsnp = 200
    _, unphased, iid_to_index, pos, freqs, hdf5 = prepare_gts(None, bed, bim, pedigree_output, ped_ids, chromosomes,
                                                              0, nsnp)
    fids, expected = impute(sibships.copy(), iid_to_index, None, unphased, ibd, pos, hdf5, "1", freqs,
                            threads=1, silent_progress=True)

    # rebuild the array inputs from the same objects
    iid = np.array([k.decode() for k, _ in sorted(iid_to_index.items(), key=lambda kv: kv[1])])
    ped = pedigree.set_index("IID").loc[iid]
    got = impute_arrays(unphased, iid, ped["FATHER_ID"].to_numpy(), ped["MOTHER_ID"].to_numpy(), ibd, pos,
                        fid=ped["FID"].to_numpy(), freqs=freqs[0], threads=1, block_snps=70)
    assert got["families"].tolist() == [f.decode() for f in fids]
    np.testing.assert_array_equal(got["imputed_par_gts"], expected)
    assert got["imputed_par_gts"].shape[0] == len(sibships) > 100
    assert np.isfinite(got["imputed_par_gts"]).all()


# ---------------------------------------------------------------------------------------------
# mate_freqs: the frequency of a single-parent family's missing parent
# ---------------------------------------------------------------------------------------------
def mate_setup(sim, parent_freq, child_freq=0.375):
    """Per-individual frequencies where the genotyped parents carry ``parent_freq`` and everyone else ``child_freq``.

    With one child in a single-parent family, the default frequency of the missing parent is
    clip(2 * child_freq - parent_freq, 0, 1). The values are exact in floating point.
    """
    n, m = sim["unphased"].shape
    freqs = np.full((n, m), child_freq)
    parents = np.flatnonzero(np.char.endswith(sim["iid"], "_p"))
    freqs[parents] = parent_freq
    return freqs, parents


def run_mate(sim, freqs, mate=None, phased=False, **kw):
    kw.setdefault("threads", 1)
    return impute_arrays(sim["unphased"], sim["iid"], sim["father"], sim["mother"],
                         ibd_dict_from_segments(*seg_arrays(sim["ibd_segs"])), sim["pos"], freqs=freqs, fid=sim["fid"],
                         phased=sim["phased"] if phased else None, mate_freqs=mate, use_backup=True, **kw)


@pytest.mark.parametrize("phased", [False, True], ids=["unphased", "phased"])
def test_mate_freqs_is_used_exactly(sim, phased):
    n, m = sim["unphased"].shape
    ref_freqs, parents = mate_setup(sim, 0.5)  # default mate frequency 2 * 0.375 - 0.5 = 0.25, unclipped
    reference = run_mate(sim, ref_freqs, phased=phased)
    single = reference["parental_status"][:, 2]

    # the parent's own frequency would give 2 * 0.375 - 1.0 < 0, which the default clips to 0
    clipped_freqs, _ = mate_setup(sim, 1.0)
    clipped = run_mate(sim, clipped_freqs, phased=phased)
    assert not np.array_equal(clipped["imputed_par_gts"][single], reference["imputed_par_gts"][single])

    mate = np.full((n, m), 0.25)
    given = run_mate(sim, clipped_freqs, mate, phased=phased)
    np.testing.assert_array_equal(given["imputed_par_gts"], reference["imputed_par_gts"])
    np.testing.assert_array_equal(given["num_observed_parental_alleles"], reference["num_observed_parental_alleles"])
    # only the single-parent families moved
    np.testing.assert_array_equal(given["imputed_par_gts"][~single], clipped["imputed_par_gts"][~single])
    assert not np.array_equal(given["imputed_par_gts"][single], clipped["imputed_par_gts"][single])


def test_mate_freqs_equal_to_the_default_formula_changes_nothing(sim):
    freqs = np.broadcast_to(sim["unphased"].mean(0) / 2.0, sim["unphased"].shape)
    default = run_mate(sim, np.ascontiguousarray(freqs))
    given = run_mate(sim, np.ascontiguousarray(freqs), sim["unphased"].mean(0) / 2.0)  # 2f - f = f, exactly
    np.testing.assert_array_equal(default["imputed_par_gts"], given["imputed_par_gts"])


def test_mate_freqs_only_reads_the_genotyped_parent_rows(sim):
    clipped_freqs, parents = mate_setup(sim, 1.0)
    n, m = clipped_freqs.shape
    mate = np.full((n, m), np.nan)
    mate[parents] = 0.25
    a = run_mate(sim, clipped_freqs, mate)
    mate2 = mate.copy()
    mate2[np.setdiff1d(np.arange(n), parents)] = 0.9  # rows that are not genotyped parents are ignored
    b = run_mate(sim, clipped_freqs, mate2)
    np.testing.assert_array_equal(a["imputed_par_gts"], b["imputed_par_gts"])


def test_mate_freqs_out_of_range_is_clipped_and_nan_falls_back(sim):
    freqs, _ = mate_setup(sim, 1.0)
    n, m = freqs.shape
    default = run_mate(sim, freqs)  # clipped default
    nan = run_mate(sim, freqs, np.full((n, m), np.nan))
    np.testing.assert_array_equal(default["imputed_par_gts"], nan["imputed_par_gts"])
    high = run_mate(sim, freqs, np.full((n, m), 1.7))
    one = run_mate(sim, freqs, np.full((n, m), 1.0))
    np.testing.assert_array_equal(high["imputed_par_gts"], one["imputed_par_gts"])
    low = run_mate(sim, freqs, np.full((n, m), -0.4))
    zero = run_mate(sim, freqs, np.full((n, m), 0.0))
    np.testing.assert_array_equal(low["imputed_par_gts"], zero["imputed_par_gts"])
    # a clipped default (0 here) is the same as the given value 0
    np.testing.assert_array_equal(default["imputed_par_gts"], zero["imputed_par_gts"])


@pytest.mark.parametrize("phased", [False, True], ids=["unphased", "phased"])
def test_mate_freqs_vector_matrix_and_blocks_agree(sim, phased):
    n, m = sim["unphased"].shape
    rng = np.random.default_rng(3)
    vec = rng.uniform(0.05, 0.95, m)
    freqs = sim["unphased"].mean(0) / 2.0
    whole = run_mate(sim, freqs, vec, phased=phased)
    matrix = run_mate(sim, freqs, np.ascontiguousarray(np.broadcast_to(vec, (n, m))), phased=phased)
    blocked = run_mate(sim, freqs, vec, phased=phased, block_snps=300)
    float32 = run_mate(sim, freqs, np.broadcast_to(vec.astype(np.float32), (n, m)), phased=phased, block_snps=450)
    np.testing.assert_array_equal(whole["imputed_par_gts"], matrix["imputed_par_gts"])
    np.testing.assert_array_equal(whole["imputed_par_gts"], blocked["imputed_par_gts"])
    np.testing.assert_allclose(whole["imputed_par_gts"], float32["imputed_par_gts"], atol=1e-4, equal_nan=True)
    # the given frequency changes the single-parent families
    plain = run_mate(sim, freqs, None, phased=phased)
    single = plain["parental_status"][:, 2]
    assert not np.array_equal(plain["imputed_par_gts"][single], whole["imputed_par_gts"][single])
    np.testing.assert_array_equal(plain["imputed_par_gts"][~single], whole["imputed_par_gts"][~single])


def test_mate_freqs_shape_is_validated(sim):
    freqs = sim["unphased"].mean(0) / 2.0
    with pytest.raises(ValueError, match="mate_freqs"):
        run_mate(sim, freqs, np.zeros((3, 4)))
