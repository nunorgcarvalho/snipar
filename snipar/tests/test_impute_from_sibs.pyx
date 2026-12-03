from snipar.imputation.impute_from_sibs import *
from snipar.imputation.impute_from_sibs cimport *
import numpy as np
import unittest
from snipar.config import nan_integer
from snipar.tests.utils import *

class TestSibImpute(SniparTest):
    def test_get_IBD_type(self):
        #check whats the condition of start and end
        ibd1 = (10, 20)
        ibd0 = (25, 40)
        ibd2 = (50, 60)
        ibd_dict = {
            (b"jack", b"jim"):[ibd1[0], ibd1[1], 1, ibd0[0], ibd0[1], 0, ibd2[0], ibd2[1], 2],
        }

        inferred_ibd0 = get_IBD_type(b"jack", b"another thing", 1, ibd_dict)
        self.assertEqual(inferred_ibd0, nan_integer, msg="error when ids are not in the dict")
        inferred_ibd0 = get_IBD_type(b"another thing", b"jack", 1, ibd_dict)
        self.assertEqual(inferred_ibd0, nan_integer, msg="error when ids are not in the dict")
        inferred_ibd0 = get_IBD_type(b"another thing", b"another thing", 1, ibd_dict)
        self.assertEqual(inferred_ibd0, nan_integer, msg="error when ids are not in the dict")

        for i in range(60):
            inferred_ibd1 = get_IBD_type(b"jack", b"jim", i, ibd_dict)
            inferred_ibd2 = get_IBD_type(b"jim", b"jack", i, ibd_dict)
            self.assertEqual(inferred_ibd1, inferred_ibd2, msg="different id order changes the result")
            if ibd0[0] <= i <= ibd0[1]:
                self.assertEqual(inferred_ibd1, 0, msg="inferred IBD is not 0")
            elif ibd1[0] <= i <= ibd1[1]:
                self.assertEqual(inferred_ibd1, 1, msg="inferred IBD is not 1")
            elif ibd2[0] <= i <= ibd2[1]:
                self.assertEqual(inferred_ibd1, 2, msg="inferred IBD is not 2")
            else:
                self.assertEqual(inferred_ibd1, nan_integer, msg="inferred IBD is not 0")

    def test_dict_to_cmap(self):
        the_dict = {
            ("A","B"):[1,2,3,4],
            ("C","D"):[1,2,3,4],
            ("E","F"):[1,2,3,4],
            ("G","H"):[1,2,3,4],
        }
        expected_result = {
            (b"A",b"B"):[1,2,3,4],
            (b"C",b"D"):[1,2,3,4],
            (b"E",b"F"):[1,2,3,4],
            (b"G",b"H"):[1,2,3,4],
        }
        result = dict_to_cmap(the_dict)
        self.assertEqual(expected_result, result, msg="dict translation is not working")

    def test_impute_snp_from_offsprings_unphased(self):
        bed = np.array([[0],[1],[2]]).astype("b")
        sib_indexes = np.array([0, 1]).astype("i")
        snp_ibd0 = np.ones((10,2)).astype("i")
        snp_ibd1 = np.ones((10,2)).astype("i")
        snp_ibd2 = np.ones((10,2)).astype("i")
        snp = 0
        f = 0.1
        cdef cpair[double, cpair[bint, float]] t
        parent_genotype_prob = np.array([(1-f)*(1-f), 2*f*(1-f), f*f])
        for i in range(3):
            for j in range(3):
                for count in range(10):
                    bed[0, snp] = i
                    bed[1, snp] = j
                    snp_ibd0[count] = [0, 1]
                    t = impute_snp_from_offsprings(snp, sib_indexes, 2, snp_ibd0, snp_ibd1, snp_ibd2, f, parent_genotype_prob, None, bed, None, count+1, 0, 0, False)
                    result, is_backup = t.first, t.second.first
                    sibsum = bed[snp_ibd0[0,0], snp] + bed[snp_ibd0[0,1], snp]
                    expected = sibsum/2
                    error_message = f"problem with type0, with sibs = {[i,j]}: result, expected = {(result, expected)}, is_backup={is_backup}"
                    self.assertAlmostEqual(result, expected, 4, msg = error_message)
                    self.assertTrue(not is_backup, error_message)

        for i in range(3):
            for j in range(3):
                for count in range(10):
                    bed[0, snp] = i
                    bed[1, snp] = j
                    snp_ibd1[count] = [0, 1]
                    t = impute_snp_from_offsprings(snp, sib_indexes, 2, snp_ibd0, snp_ibd1, snp_ibd2, f, parent_genotype_prob, None, bed, None, 0, count+1, 1, False)
                    result, is_backup = t.first, t.second.first
                    sibsum = bed[snp_ibd1[0,0], snp] + bed[snp_ibd1[0,1], snp]
                    expected_results = [f, 1+f, 1+2*f, 2+f, 3+f]
                    expected = expected_results[int(sibsum)]/2
                    error_message = f"problem with type1, with sibs = {[i,j]}: result, expected = {(result, expected)}, is_backup={is_backup}"
                    self.assertTrue(not is_backup, error_message)
                    if abs(i-j) == 2:
                        self.assertTrue(np.isnan(result), error_message)
                    else:
                        self.assertAlmostEqual(result, expected, 4, msg = error_message)


        for i in range(3):
            for j in range(3):
                for count in range(10):
                    bed[0, snp] = i
                    bed[1, snp] = j
                    snp_ibd2[count] = [0, 1]
                    t = impute_snp_from_offsprings(snp, sib_indexes,  2, snp_ibd0, snp_ibd1, snp_ibd2, f, parent_genotype_prob, None, bed, None, 0, 0, count+1, False)
                    result, is_backup = t.first, t.second.first
                    sibsum = bed[snp_ibd2[0,0], snp] + bed[snp_ibd2[0,1], snp]
                    expected = sibsum/4+f
                    error_message = f"problem with type2, with sibs = {[i,j]}: result, expected = {(result, expected)}, is_backup={is_backup}"
                    self.assertTrue(not is_backup, error_message)
                    #TODO add tests for backup imputation
                    if i!=j:
                        self.assertTrue(np.isnan(result), error_message)
                    else:
                        self.assertAlmostEqual(result, expected, 4, msg = error_message)

    def test_impute_snp_from_offsprings_backup(self):
        # backup imputation must return the posterior mean of the mean parental genotype,
        # sum over (g1, g2) of (g1+g2)/2 * Pr(g1, g2 | offspring genotypes)
        f = 0.1
        parent_genotype_prob = np.array([(1-f)*(1-f), 2*f*(1-f), f*f])
        snp_ibd = np.ones((1,2)).astype("i")
        sib_indexes = np.array([0, 1]).astype("i")
        snp = 0
        cdef cpair[double, cpair[bint, float]] t
        def transmit(g1, g2, gs):
            # Pr(offspring genotype gs | parental genotypes g1, g2): each parent passes an allele with prob g/2
            p1, p2 = g1/2., g2/2.
            return [(1-p1)*(1-p2), p1*(1-p2)+(1-p1)*p2, p1*p2][gs]
        for i in range(3):
            for j in range(3):
                bed = np.array([[i],[j]]).astype("b")
                post = {}
                for g1 in range(3):
                    for g2 in range(3):
                        post[(g1, g2)] = parent_genotype_prob[g1]*parent_genotype_prob[g2]*transmit(g1, g2, i)*transmit(g1, g2, j)
                total = sum(post.values())
                expected = sum((g1+g2)/2.*w for (g1, g2), w in post.items())/total
                t = impute_snp_from_offsprings(snp, sib_indexes, 2, snp_ibd, snp_ibd, snp_ibd, f, parent_genotype_prob, None, bed, None, 0, 0, 0, True)
                result, is_backup = t.first, t.second.first
                error_message = f"problem with backup, with sibs = {[i,j]}: result, expected = {(result, expected)}"
                self.assertTrue(is_backup, error_message)
                self.assertAlmostEqual(result, expected, 8, msg=error_message)

    def test_impute_snp_from_parent_offsprings_phased_ibd1_hap_index(self):
        # one genotyped parent, two sibs that are IBD1. The haplotype the sibs share can sit at a different
        # haplotype index in each sib (labels with no parent of origin). The missing parent's shared allele is
        # sib 2's haplotype at sib 2's shared index, whatever sib 1's index is.
        f = 0.1
        sib_indexes = np.array([0, 1]).astype("i")
        parent_genotype_prob = np.array([(1-f)*(1-f), 2*f*(1-f), f*f])
        snp = 0
        snp_ibd0 = np.zeros((1, 2)).astype("i")
        snp_ibd1 = np.array([[0, 1]]).astype("i")
        snp_ibd2 = np.zeros((1, 2)).astype("i")
        cdef cpair[cpair[double, float], cpair[int, bint]] t
        for s1 in range(2):
            for s2 in range(2):
                for shared_from_parent in (False, True):
                    for a in range(4):
                        # a encodes the two non-shared haplotype values of the sibs (2 bits)
                        x1, x2 = a & 1, (a >> 1) & 1
                        for v in range(2):
                            phased = np.zeros((3, 1, 2)).astype("b")
                            sib_hap = np.zeros((1, 4, 1)).astype("i")
                            sib_hap[0, 2*s1 + s2, 0] = 1  # haplotype pair (s1, s2): 0-0, 0-1, 1-0, 1-1
                            po = np.zeros((2, 4, 1)).astype("i")
                            if shared_from_parent:
                                # the shared haplotype is the genotyped parent's: it sits at the parent-derived index
                                o1, o2 = s1, s2
                            else:
                                o1, o2 = 1 - s1, 1 - s2
                            po[0, o1, 0] = 1  # parent haplotype 0 -> offspring haplotype o1
                            po[1, o2, 0] = 1
                            phased[0, 0, s1] = v
                            phased[1, 0, s2] = v
                            phased[0, 0, 1 - s1] = x1
                            phased[1, 0, 1 - s2] = x2
                            unphased = np.zeros((3, 1)).astype("b")
                            unphased[0, 0] = phased[0, 0, 0] + phased[0, 0, 1]
                            unphased[1, 0] = phased[1, 0, 0] + phased[1, 0, 1]
                            unphased[2, 0] = 1
                            t = impute_snp_from_parent_offsprings(snp, 2, sib_indexes, 2, snp_ibd0, snp_ibd1, snp_ibd2, f, parent_genotype_prob, phased, unphased, sib_hap, po, 0, 1, 0, False)
                            result = t.first.first
                            if shared_from_parent:
                                expected = phased[0, 0, 1 - s1] + phased[1, 0, 1 - s2]
                            else:
                                expected = phased[1, 0, s2] + f
                            msg = f"s1, s2, from_parent, x1, x2, v = {(s1, s2, shared_from_parent, x1, x2, v)}: result, expected = {(result, expected)}"
                            self.assertAlmostEqual(result, expected, 5, msg=msg)

    def test_get_IBD(self):
        length = 1000
        half_window = 100
        hap1 = np.array([1 for i in range(1000)]).astype("b")
        hap2 = np.array([1 for i in range(1000)]).astype("b")
        agreement_count = np.array([0 for i in range(1000)]).astype("i")
        agreement_percentage = np.array([0. for i in range(1000)])
        agreement = np.array([0 for i in range(1000)]).astype("i")
        get_IBD(hap1, hap2, length, half_window, 0.5, agreement_count, agreement_percentage, agreement)

        for i in range(length):
            self.assertEqual(agreement[i], 1)
        for i in range(length):
            self.assertAlmostEqual(agreement_percentage[i], 1.)

        hap1[[i%2==0 for i in range(length)]] = 0
        hap2[[i%2==0 for i in range(length)]] = 0
        get_IBD(hap1, hap2, length, half_window, 0.5, agreement_count, agreement_percentage, agreement)
        for i in range(length):
            self.assertEqual(agreement[i], 1)
        for i in range(length):
            self.assertAlmostEqual(agreement_percentage[i], 1.)

        hap1 = np.array([i//500 for i in range(1000)]).astype("b")
        hap2 = np.array([i//500 for i in range(1000)]).astype("b")
        get_IBD(hap1, hap2, length, half_window, 0.5, agreement_count, agreement_percentage, agreement)
        for i in range(length):
            self.assertEqual(agreement[i], 1)
        
        hap1 = np.array([i//500 for i in range(1000)]).astype("b")
        hap2 = np.array([1 for i in range(1000)]).astype("b")
        get_IBD(hap1, hap2, length, half_window, 0.9999, agreement_count, agreement_percentage, agreement)

        for i in range(500+half_window):
            self.assertEqual(agreement[i], 0)
        for i in range(500+half_window, length):
            self.assertEqual(agreement[i], 1)
