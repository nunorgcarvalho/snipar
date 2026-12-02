"""In-memory (array) interface to the sibling-based parental imputation.

The file-based pipeline (``snipar.scripts.impute`` and ``snipar.scripts.ibd``) reads genotypes, the
pedigree and the IBD segments from files. The functions here take the same inputs as numpy arrays and
call the same Cython imputation core (:func:`snipar.imputation.impute_from_sibs.impute`) and the same
sibling-pair IBD HMM (:func:`snipar.ibd.infer_ibd`), so results agree with the file pipeline.

Functions
---------
    sibships_from_arrays
    sibpairs_from_sibships
    ibd_dict_from_segments
    impute_arrays
    infer_ibd_arrays

Conventions
-----------
- Genotypes are ``(n, m)`` arrays counting one allele (0, 1, 2). Missing calls are
  ``snipar.config.nan_integer`` (-11) in integer arrays and NaN in float arrays. Phased genotypes are
  ``(n, m, 2)`` with 0/1 per haplotype and the same missing conventions. Values outside the valid range
  are treated as missing, as in the file pipeline.
- Individual and family labels are ``str`` in the public interface. The Cython core needs ``bytes`` for
  the family members and ``str`` keys for the IBD dictionary. This module converts between them, so the
  caller never has to.
- ``imputed_par_gts`` is on the per-parent dosage scale [0, 2]. With one parent genotyped it is the
  expected genotype of the missing parent. With neither parent genotyped it is the expected mean
  genotype of the two parents, so the parental sum is twice this value.
- Only numpy, pandas and the compiled core are imported at module level. ``snipar.ibd`` (numba, and
  pysnptools through ``snipar.read``) is imported when :func:`infer_ibd_arrays` is called.
"""
import logging

import numpy as np
import pandas as pd

from snipar.config import nan_integer
from snipar.imputation.impute_from_sibs import impute

__all__ = ["sibships_from_arrays", "sibpairs_from_sibships", "ibd_dict_from_segments", "impute_arrays",
           "infer_ibd_arrays"]

_DIAGNOSTICS = ("ratio_ibd0", "mendelian_error_ratio", "estimated_genotyping_error",
                "sib_ratio_backup", "parent_ratio_backup")


def _as_str(x):
    """Return a 1-d numpy array of ``str`` for an array of str, bytes or numbers."""
    x = np.asarray(x)
    if x.dtype.kind == "S":
        return np.char.decode(x, "ascii")
    return x.astype(str)


def _geno_to_int8(a, upper):
    """Return ``a`` as int8 with ``nan_integer`` for missing and out-of-range values.

    An int8 array whose values are all valid is returned without a copy.
    """
    a = np.asarray(a)
    if a.dtype == np.int8:
        bad = (a < 0) | (a > upper)
        bad &= (a != nan_integer)
        if not bad.any():
            return a
        a = a.copy()
        a[bad] = nan_integer
        return a
    if a.dtype.kind == "f":
        out = np.full(a.shape, nan_integer, dtype=np.int8)
        ok = (a >= 0) & (a <= upper)  # False for NaN
        out[ok] = a[ok].astype(np.int8)
        return out
    out = np.full(a.shape, nan_integer, dtype=np.int8)
    ok = (a >= 0) & (a <= upper)
    out[ok] = a[ok].astype(np.int8)
    return out


def sibships_from_arrays(iid, father_id, mother_id, genotyped=None, fid=None, nan_id="0"):
    """Build the table of families to impute from pedigree arrays (no file reads).

    This is the pedigree half of :func:`snipar.imputation.preprocess_data.prepare_data`.

    Args:
        iid : array-like of str, shape (n,)
            Individuals in the pedigree.
        father_id, mother_id : array-like of str, shape (n,)
            Parent labels of each individual. ``nan_id`` marks an unknown parent.
        genotyped : array-like of bool, shape (n,), optional
            Which individuals have genotypes. Default: all of them. Parents count as genotyped when
            their label is in ``iid[genotyped]``.
        fid : array-like of str, shape (n,), optional
            Family labels. Default: ``"<father>_<mother>"``.
        nan_id : str
            Label of an unknown parent. Individuals with an unknown father or mother are skipped, as in
            the file pipeline.

    Returns:
        pandas.DataFrame
            One row per family with columns ``FID, FATHER_ID, MOTHER_ID`` (bytes), ``has_father,
            has_mother`` (bool), ``IID`` (list of bytes, the genotyped offspring), ``sib_count`` and
            ``single_parent``. Only families that can be imputed are kept: more than one genotyped
            offspring, or exactly one genotyped parent. Families with both parents genotyped are skipped.
    """
    iid = _as_str(iid)
    father_id = _as_str(father_id)
    mother_id = _as_str(mother_id)
    n = iid.shape[0]
    if father_id.shape[0] != n or mother_id.shape[0] != n:
        raise ValueError("iid, father_id and mother_id must have the same length")
    if len(set(iid.tolist())) != n:
        raise ValueError("iid contains duplicates")
    if genotyped is None:
        genotyped = np.ones(n, dtype=bool)
    genotyped = np.asarray(genotyped, dtype=bool)
    if fid is None:
        fid = np.char.add(np.char.add(father_id, "_"), mother_id)
    fid = _as_str(fid)
    ped = pd.DataFrame({"FID": fid, "IID": iid, "FATHER_ID": father_id, "MOTHER_ID": mother_id})
    gen_ids = set(iid[genotyped].tolist())
    ped = ped[genotyped].copy()
    ped["has_father"] = ped["FATHER_ID"].isin(gen_ids)
    ped["has_mother"] = ped["MOTHER_ID"].isin(gen_ids)
    # offspring of families with at most one genotyped parent and no unknown parent label
    ped = ped[~(ped["has_father"] & ped["has_mother"])]
    ped = ped[(ped["FATHER_ID"] != nan_id) & (ped["MOTHER_ID"] != nan_id)]
    key = ["FID", "FATHER_ID", "MOTHER_ID", "has_father", "has_mother"]
    ped[["FID", "IID", "FATHER_ID", "MOTHER_ID"]] = ped[["FID", "IID", "FATHER_ID", "MOTHER_ID"]].astype("S")
    sibships = ped.groupby(key).agg({"IID": list}).reset_index()
    sibships["sib_count"] = sibships["IID"].apply(len)
    sibships["single_parent"] = sibships["has_father"] ^ sibships["has_mother"]
    sibships = sibships[(sibships["sib_count"] > 1) | sibships["single_parent"]].reset_index(drop=True)
    return sibships


def sibpairs_from_sibships(sibships, iid):
    """List the sibling pairs of the multi-offspring families as row indices.

    Args:
        sibships : pandas.DataFrame
            Output of :func:`sibships_from_arrays`.
        iid : array-like of str, shape (n,)
            Labels of the genotype rows.

    Returns:
        numpy.ndarray
            ``(P, 2)`` int64 array of row indices, one row per pair of genotyped siblings.
    """
    row = {x: k for k, x in enumerate(_as_str(iid).tolist())}
    pairs = []
    for sibs in sibships["IID"]:
        sibs = [row[s.decode("ascii")] for s in sibs]
        for i in range(1, len(sibs)):
            for j in range(i):
                pairs.append((sibs[j], sibs[i]))
    return np.array(pairs, dtype=np.int64).reshape(-1, 2)


def ibd_dict_from_segments(id1, id2, start_bp, end_bp, state):
    """Convert IBD segment arrays into the dictionary the imputation core reads.

    Args:
        id1, id2 : array-like, shape (S,)
            Labels of the two individuals of each segment (str; bytes and numbers are converted to str).
        start_bp, end_bp : array-like of int, shape (S,)
            Segment limits in base pairs, both inclusive.
        state : array-like of int, shape (S,)
            IBD state (0, 1 or 2).

    Returns:
        dict
            ``{(str id1, str id2): [start0, end0, state0, start1, end1, state1, ...]}``. The keys are
            ``str``, which the core requires, and the segments of a pair are sorted by start. Either order
            of a pair is found by the core.
    """
    id1 = _as_str(id1)
    id2 = _as_str(id2)
    start_bp = np.asarray(start_bp, dtype=np.int64)
    end_bp = np.asarray(end_bp, dtype=np.int64)
    state = np.asarray(state, dtype=np.int64)
    if not (len(id1) == len(id2) == len(start_bp) == len(end_bp) == len(state)):
        raise ValueError("segment arrays must have the same length")
    if len(state) and (state.min() < 0 or state.max() > 2):
        raise ValueError("IBD states must be 0, 1 or 2")
    order = np.lexsort((start_bp, id2, id1))
    segs = np.column_stack((start_bp, end_bp, state))[order]
    id1, id2 = id1[order], id2[order]
    ibd = {}
    if len(id1) == 0:
        return ibd
    new = np.r_[True, (id1[1:] != id1[:-1]) | (id2[1:] != id2[:-1])]
    starts = np.flatnonzero(new)
    stops = np.r_[starts[1:], len(id1)]
    for a, b in zip(starts, stops):
        ibd[(str(id1[a]), str(id2[a]))] = segs[a:b].ravel().tolist()
    return ibd


def _ibd_to_dict(ibd):
    """Accept an IBD dictionary or a tuple of segment arrays ``(id1, id2, start_bp, end_bp, state)``."""
    if ibd is None:
        return {}
    if isinstance(ibd, dict):
        for k in ibd:
            if not (isinstance(k, tuple) and len(k) == 2 and all(isinstance(x, str) for x in k)):
                raise TypeError("IBD dictionary keys must be (str, str) pairs; bytes keys are not found by the core")
            break
        return ibd
    return ibd_dict_from_segments(*ibd)


def _freq_view(f, n):
    """Zero-copy ``(n, m)`` view of an ``(m,)`` frequency vector, as the core wants one row per individual."""
    f = np.ascontiguousarray(f, dtype=np.float64)
    # np.broadcast_to would be read-only, which the core's typed buffer rejects.
    return np.lib.stride_tricks.as_strided(f, shape=(n, f.shape[0]), strides=(0, f.strides[0]))


def impute_arrays(unphased, iid, father_id, mother_id, ibd, pos, *, phased=None, freqs=None, fid=None,
                  threads=1, use_backup=False, half_window=50, ibd_threshold=0.999, block_snps=None,
                  chromosome="1", dtype=np.float64, nan_id="0", mate_freqs=None):
    """Impute missing parental genotypes from sibling and parent-offspring data held in memory.

    Args:
        unphased : numpy.ndarray, shape (n, m), optional
            Genotypes (see the module docstring for the missing-value conventions). May be None if
            ``phased`` is given, in which case it is the sum of the two haplotypes.
        iid : array-like of str, shape (n,)
            Labels of the genotype rows.
        father_id, mother_id : array-like of str, shape (n,)
            Parent labels of each row. A parent is genotyped if its label is in ``iid``. Give a
            parent who is not genotyped a placeholder label (for example ``"<family>_father"``): rows whose
            father or mother label is ``nan_id`` are skipped, as in the file pipeline. Families with both
            parents genotyped are not imputed.
        ibd : dict or tuple or None
            ``{(str, str): [start, end, state, ...]}`` (see :func:`ibd_dict_from_segments`), or a tuple
            of segment arrays ``(id1, id2, start_bp, end_bp, state)``. Needed whenever a family has more
            than one genotyped offspring.
        pos : array-like of int, shape (m,)
            Base-pair position of each SNP, in the same coordinates as the IBD segments.
        phased : numpy.ndarray, shape (n, m, 2), optional
            Phased genotypes. Used for the haplotype-level imputation, which is more accurate.
        freqs : array-like, shape (m,) or (n, m), optional
            Allele frequencies of the counted allele. A vector is broadcast without copying. Default:
            the sample frequency of the rows in ``unphased``.
        fid : array-like of str, shape (n,), optional
            Family labels (see :func:`sibships_from_arrays`).
        threads : int
            OpenMP threads of the core (parallel over families).
        use_backup : bool
            Use the backup imputation where no IBD information is available.
        half_window, ibd_threshold :
            Haplotype IBD detection settings of the core (phased mode only).
        block_snps : int, optional
            Impute this many SNPs at a time. This bounds the memory of the core, which allocates about
            ``16 * n_families * block`` bytes plus per-thread buffers that scale with the block. In phased
            mode each block is extended by ``half_window`` SNPs on both sides so that block edges do not
            change the result. Default: all SNPs in one block.
        chromosome : str
            Label used in log messages only.
        dtype : numpy dtype
            Output dtype of ``imputed_par_gts``.
        nan_id : str
            Label of an unknown parent.
        mate_freqs : array-like, shape (m,) or (n, m), optional
            Allele frequency of the missing parent in single-parent families. Row ``r`` holds the frequency
            for the family whose genotyped parent is genotype row ``r``, so it is indexed by the genotyped
            parent's row (rows of other individuals are ignored). A vector is broadcast without copying.
            When given, the core uses this frequency exactly instead of
            ``clip(2 * mean offspring frequency - genotyped parent's frequency, 0, 1)``. Values are clipped to
            [0, 1], and NaN entries fall back to that formula. Families with no genotyped parent are not
            affected, and ``freqs`` still gives the frequency of the offspring and of the genotyped
            parent. Blocked like ``freqs``. Default None: outputs are identical to a run without the argument.

    Returns:
        dict
            ``families`` (F,) str family labels; ``parental_status`` (F, 3) bool columns
            ``has_father, has_mother, single_parent``; ``offspring`` list of F int arrays of genotype
            rows (the offspring of each family); ``parent`` (F,) int array, row of the genotyped parent
            for single-parent families and -1 otherwise; ``imputed_par_gts`` (F, m) per-parent dosage
            (NaN where not imputed); ``num_observed_parental_alleles`` (F, m) float16; and the per-SNP
            diagnostics of the file pipeline (``ratio_ibd0``, ``mendelian_error_ratio``,
            ``estimated_genotyping_error``, ``sib_ratio_backup``, ``parent_ratio_backup``), each (m,).
            The core increments the counters behind ``ratio_ibd0`` without a lock in its parallel loop, so
            with ``threads > 1`` that one diagnostic can be off by a count or two; the imputed values are
            deterministic.
    """
    if unphased is None and phased is None:
        raise ValueError("provide unphased and/or phased genotypes")
    if phased is not None:
        phased = _geno_to_int8(phased, 1)
        if phased.ndim != 3 or phased.shape[2] != 2:
            raise ValueError("phased must have shape (n, m, 2)")
    if unphased is None:
        miss = (phased == nan_integer).any(axis=2)
        unphased = np.where(miss, nan_integer, phased[:, :, 0] + phased[:, :, 1]).astype(np.int8)
    else:
        unphased = _geno_to_int8(unphased, 2)
    n, m = unphased.shape
    if phased is not None and phased.shape[:2] != (n, m):
        raise ValueError("phased and unphased shapes disagree")
    iid = _as_str(iid)
    if iid.shape[0] != n:
        raise ValueError("iid must have one label per genotype row")
    pos = np.asarray(pos, dtype=np.int64)
    if pos.shape != (m,):
        raise ValueError("pos must have one position per SNP")
    if freqs is None:
        miss = unphased == nan_integer
        count = (~miss).sum(axis=0)
        total = np.where(miss, 0, unphased).sum(axis=0, dtype=np.float64)
        af = np.divide(total, count, out=np.full(m, np.nan), where=count > 0) / 2.0
    else:
        af = np.asarray(freqs, dtype=np.float64)
    if af.ndim == 2 and af.shape != (n, m):
        raise ValueError("freqs must be (m,) or (n, m)")
    if af.ndim == 1 and af.shape != (m,):
        raise ValueError("freqs must be (m,) or (n, m)")

    if mate_freqs is not None:
        mate_freqs = np.asarray(mate_freqs)
        if mate_freqs.shape not in ((m,), (n, m)):
            raise ValueError("mate_freqs must be (m,) or (n, m)")

    sibships = sibships_from_arrays(iid, father_id, mother_id, fid=fid, nan_id=nan_id)
    F = sibships.shape[0]
    row = {x: k for k, x in enumerate(iid.tolist())}
    offspring = [np.array([row[s.decode("ascii")] for s in sibs], dtype=np.int64) for sibs in sibships["IID"]]
    parent = np.full(F, -1, dtype=np.int64)
    for k in range(F):
        if sibships["single_parent"].iloc[k]:
            label = sibships["FATHER_ID" if sibships["has_father"].iloc[k] else "MOTHER_ID"].iloc[k]
            parent[k] = row[label.decode("ascii")]
    out = {"families": np.array([x.decode("ascii") for x in sibships["FID"]], dtype=str),
           "parental_status": sibships[["has_father", "has_mother", "single_parent"]].to_numpy(dtype=bool),
           "offspring": offspring, "parent": parent}
    out["imputed_par_gts"] = np.full((F, m), np.nan, dtype=dtype)
    out["num_observed_parental_alleles"] = np.full((F, m), np.nan, dtype=np.float16)
    for k in _DIAGNOSTICS:
        out[k] = np.full(m, np.nan)
    if F == 0:
        logging.warning("No families to impute")
        return out
    ibd = _ibd_to_dict(ibd)
    if not ibd and (sibships["sib_count"] > 1).any():
        raise ValueError("IBD segments are required when a family has more than one genotyped offspring")

    iid_to_index = {x.encode("ascii"): k for x, k in row.items()}
    if block_snps is None:
        block_snps = m
    block_snps = max(int(block_snps), 1)
    overlap = int(half_window) if phased is not None else 0
    for a in range(0, m, block_snps):
        b = min(a + block_snps, m)
        lo, hi = max(a - overlap, 0), min(b + overlap, m)
        f_block = af[:, lo:hi] if af.ndim == 2 else _freq_view(af[lo:hi], n)
        if mate_freqs is None:
            mate_block = None
        elif mate_freqs.ndim == 2:
            mate_block = np.asarray(mate_freqs[:, lo:hi], dtype=np.float64)
        else:
            mate_block = _freq_view(mate_freqs[lo:hi], n)
        diagnostics = {}
        _, imputed = impute(sibships.copy(), iid_to_index,
                            None if phased is None else phased[:, lo:hi],
                            unphased[:, lo:hi], ibd, pos[lo:hi], diagnostics, str(chromosome), f_block,
                            output_address=None, threads=threads, half_window=half_window,
                            ibd_threshold=ibd_threshold, silent_progress=True, use_backup=use_backup,
                            mate_freqs=mate_block)
        keep = slice(a - lo, b - lo)
        out["imputed_par_gts"][:, a:b] = imputed[:, keep]
        out["num_observed_parental_alleles"][:, a:b] = diagnostics["num_observed_parental_alleles"][:, keep]
        for k in _DIAGNOSTICS:
            out[k][a:b] = diagnostics[k][keep]
    return out


def infer_ibd_arrays(gts, pairs, cm, pos, *, freqs=None, error_probs=1e-4, ld_weights=True, min_length=0.01,
                     min_maf=0.01, max_missing=5.0, ld_sample=1000, seed=None, threads=None, iid=None):
    """Infer IBD segments between sibling pairs with snipar's HMM, from arrays in memory.

    Equivalent to :func:`snipar.ibd.infer_ibd_chr` with the file reading and writing taken out.

    Args:
        gts : numpy.ndarray, shape (n, m)
            Unphased genotypes (see the module docstring for the missing-value conventions).
        pairs : numpy.ndarray, shape (P, 2)
            Row indices into ``gts`` of the two siblings of each pair.
        cm : array-like, shape (m,)
            Genetic position of each SNP in cM, non-decreasing.
        pos : array-like of int, shape (m,)
            Base-pair position of each SNP.
        freqs : array-like, shape (m,), optional
            Allele frequencies of the counted allele. Default: the sample frequency over the rows in ``pairs``.
        error_probs : float or array-like, shape (m,)
            Genotyping error probability per SNP.
        ld_weights : bool
            Weight each SNP by the inverse of its LD score (as the file pipeline does) instead of 1.
        min_length : float
            Segments shorter than this many cM are merged into their neighbors.
        min_maf, max_missing :
            SNPs with a minor allele frequency below ``min_maf`` or more than ``max_missing`` percent
            missing calls (among the rows in ``pairs``) are not used. Segments only describe the SNPs used.
        ld_sample : int
            Number of individuals used to compute LD scores.
        seed : int, optional
            Seed for the LD-score sample.
        threads : int, optional
            Numba threads for the HMM (parallel over pairs). Default: numba's setting.
        iid : array-like of str, shape (n,), optional
            Row labels. If given, ``id1`` and ``id2`` labels are added to the result.

    Returns:
        dict
            Segment arrays, one row per segment: ``pair`` (index into ``pairs``), ``start_bp``, ``end_bp``,
            ``state`` (0, 1 or 2), ``length_cm``, ``start_snp``, ``end_snp`` (indices into the SNPs of
            ``gts``), and ``id1``, ``id2`` if ``iid`` was given. ``snps`` is the index array of SNPs used.
            Pass the segment arrays to :func:`ibd_dict_from_segments` to feed :func:`impute_arrays`.
    """
    import numba
    from snipar.ibd import infer_ibd, smooth_ibd
    from snipar.ld import compute_ld_scores

    gts = np.asarray(gts)
    if gts.ndim != 2:
        raise ValueError("gts must be (n, m)")
    n, m = gts.shape
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    if pairs.shape[0] == 0:
        raise ValueError("no sibling pairs")
    cm = np.asarray(cm, dtype=np.float64)
    pos = np.asarray(pos, dtype=np.int64)
    if cm.shape != (m,) or pos.shape != (m,):
        raise ValueError("cm and pos must have one value per SNP")
    if np.any(np.diff(cm) < 0):
        raise ValueError("cm must be non-decreasing")
    g = _geno_to_int8(gts, 2)
    used_rows = np.unique(pairs)
    g_used = g[used_rows]
    miss = g_used == nan_integer
    if freqs is None:
        count = (~miss).sum(axis=0)
        total = np.where(miss, 0, g_used).sum(axis=0, dtype=np.float64)
        f = np.divide(total, count, out=np.full(m, np.nan), where=count > 0) / 2.0
    else:
        f = np.asarray(freqs, dtype=np.float64)
        if f.shape != (m,):
            raise ValueError("freqs must have one value per SNP")
    perr = np.broadcast_to(np.asarray(error_probs, dtype=np.float64), (m,))
    maf = np.minimum(f, 1.0 - f)
    snps = np.flatnonzero((maf >= min_maf) & (miss.mean(axis=0) * 100.0 <= max_missing))
    if snps.size == 0:
        raise ValueError("no SNPs pass the MAF and missingness filters")

    gf = g[:, snps].astype(np.float64)
    gf[g[:, snps] == nan_integer] = np.nan
    cm_u, pos_u = cm[snps], pos[snps]
    if ld_weights:
        rng = np.random.default_rng(seed)
        sample = rng.choice(used_rows, size=min(ld_sample, used_rows.size), replace=False)
        ld = compute_ld_scores(np.ascontiguousarray(gf[sample]), cm_u, max_dist=1)
        weights = np.power(ld, -1)
    else:
        weights = np.ones(snps.size)

    previous = numba.get_num_threads()
    try:
        if threads is not None:
            numba.set_num_threads(max(1, min(int(threads), numba.config.NUMBA_NUM_THREADS)))
        path = infer_ibd(pairs, gf, f[snps], cm_u, weights, np.ascontiguousarray(perr[snps]))
    finally:
        numba.set_num_threads(previous)
    path, allsegs = smooth_ibd(path, cm_u, snps, pos_u, min_length)

    cols = {k: [] for k in ("pair", "start_bp", "end_bp", "state", "length_cm", "start_snp", "end_snp")}
    for p, segments in enumerate(allsegs):
        for s in segments:
            cols["pair"].append(p)
            cols["start_bp"].append(s.start_bp)
            cols["end_bp"].append(s.end_bp)
            cols["state"].append(s.state)
            cols["length_cm"].append(s.length)
            cols["start_snp"].append(s.start_snp)
            cols["end_snp"].append(s.end_snp)
    result = {"pair": np.array(cols["pair"], dtype=np.int64),
              "start_bp": np.array(cols["start_bp"], dtype=np.int64),
              "end_bp": np.array(cols["end_bp"], dtype=np.int64),
              "state": np.array(cols["state"], dtype=np.int8),
              "length_cm": np.array(cols["length_cm"], dtype=np.float64),
              "start_snp": np.array(cols["start_snp"], dtype=np.int64),
              "end_snp": np.array(cols["end_snp"], dtype=np.int64),
              "snps": snps}
    if iid is not None:
        iid = _as_str(iid)
        result["id1"] = iid[pairs[result["pair"], 0]]
        result["id2"] = iid[pairs[result["pair"], 1]]
    return result
