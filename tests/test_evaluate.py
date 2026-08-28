"""
Tests for the retrieval metrics.

These confirm that the published BRENDA TrEMBL results reproduce from the
shipped supporting data. Nothing here needs a GPU or the language models: it
runs off supporting_information/S8_Data_embeddings.
"""
from pathlib import Path

import numpy as np
import pytest

from funcseek.evaluate import (
    compute_centroids,
    ec_level,
    l2_normalise,
    nn_top1,
    precision_at_k,
)

SI = Path(__file__).parent.parent / 'supporting_information' / 'S8_Data_embeddings'
BRENDA_FUNCSEEK = SI / 'brenda_trembl_projected.npz'
BRENDA_CLEAN = SI / 'brenda_trembl_clean_projected.npz'

# Table 6: EC4 Precision@K on the BRENDA-validated TrEMBL set.
EXPECTED_EC4 = {
    'FuncSeek': {1: 97.3, 5: 96.8, 10: 96.1},
    'CLEAN':    {1: 94.8, 5: 91.0, 10: 86.7},
}
EXPECTED_ELIGIBLE_AT_10 = 4269

pytestmark = pytest.mark.skipif(
    not BRENDA_FUNCSEEK.exists(),
    reason='supporting_information embeddings are not present',
)


@pytest.fixture(scope='module')
def brenda():
    with np.load(BRENDA_FUNCSEEK, allow_pickle=True) as z:
        emb = z['embeddings']
        ids = np.array([str(p) for p in z['protein_ids']])
        ec = np.array([str(e) for e in z['ec_numbers']])
    return emb, ids, ec


@pytest.fixture(scope='module')
def brenda_clean(brenda):
    _, ids, _ = brenda
    with np.load(BRENDA_CLEAN, allow_pickle=True) as z:
        emb = z['embeddings']
        clean_ids = np.array([str(p) for p in z['protein_ids']])
    # Align the baseline to the FuncSeek row order before comparing.
    position = {pid: i for i, pid in enumerate(clean_ids)}
    return emb[np.array([position[p] for p in ids])]


def test_ec_level_truncates():
    assert ec_level('1.2.3.4', 3) == '1.2.3'
    assert ec_level('1.2.3.4', 1) == '1'
    assert ec_level('1.2', 4) == ''


def test_l2_normalise_gives_unit_rows():
    norms = np.linalg.norm(l2_normalise(np.random.default_rng(0).normal(size=(20, 8))), axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_brenda_set_size(brenda):
    emb, ids, ec = brenda
    assert len(emb) == 8031
    assert len(ids) == len(ec) == 8031


def test_funcseek_reproduces_table6(brenda):
    emb, _, ec = brenda
    labels = np.array([ec_level(e, 4) for e in ec])
    result = precision_at_k(emb, labels, [1, 5, 10])
    assert result[10]['n_eligible'] == EXPECTED_ELIGIBLE_AT_10
    for k, expected in EXPECTED_EC4['FuncSeek'].items():
        assert result[k]['precision'] * 100 == pytest.approx(expected, abs=0.05)


def test_clean_baseline_reproduces_table6(brenda, brenda_clean):
    _, _, ec = brenda
    labels = np.array([ec_level(e, 4) for e in ec])
    result = precision_at_k(brenda_clean, labels, [1, 5, 10])
    assert result[10]['n_eligible'] == EXPECTED_ELIGIBLE_AT_10
    for k, expected in EXPECTED_EC4['CLEAN'].items():
        assert result[k]['precision'] * 100 == pytest.approx(expected, abs=0.05)


def test_funcseek_beats_clean_at_every_k(brenda, brenda_clean):
    _, _, ec = brenda
    labels = np.array([ec_level(e, 4) for e in ec])
    fs = precision_at_k(brenda[0], labels, [1, 5, 10])
    cl = precision_at_k(brenda_clean, labels, [1, 5, 10])
    for k in (1, 5, 10):
        assert fs[k]['precision'] > cl[k]['precision']


def test_eligible_cohort_is_fixed_across_k(brenda):
    emb, _, ec = brenda
    labels = np.array([ec_level(e, 4) for e in ec])
    result = precision_at_k(emb, labels, [1, 5, 10])
    assert len({r['n_eligible'] for r in result.values()}) == 1


def test_precision_at_k_rejects_oversized_k(brenda):
    emb, _, ec = brenda
    labels = np.array([ec_level(e, 4) for e in ec])
    with pytest.raises(ValueError):
        precision_at_k(emb[:50], labels[:50], [50])


def test_precision_at_k_rejects_length_mismatch(brenda):
    emb, _, ec = brenda
    with pytest.raises(ValueError):
        precision_at_k(emb, np.array([ec_level(e, 4) for e in ec])[:-1], [1])


def test_centroids_are_unit_norm_and_one_per_label(brenda):
    emb, _, ec = brenda
    labels = np.array([ec_level(e, 1) for e in ec])
    names, centroids = compute_centroids(emb, labels)
    assert len(names) == len(set(labels))
    assert np.allclose(np.linalg.norm(centroids, axis=1), 1.0, atol=1e-5)


def test_nn_top1_retrieves_self_when_query_is_in_index(brenda):
    emb, _, ec = brenda
    labels = np.array([ec_level(e, 4) for e in ec])
    subset = slice(0, 200)
    predicted = nn_top1(emb[subset], emb[subset], labels[subset])
    assert (predicted == labels[subset]).all()
