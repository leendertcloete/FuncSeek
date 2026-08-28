"""
Integration tests for the FuncSeek CLI pipeline.

Runs build-db (all 3 PLMs) + build-index once per session (via conftest fixtures),
then tests that query returns functionally correct nearest neighbours.

Expected: querying any ADH isozyme should rank the other two ADH isozymes
above the dissimilar proteins (lysozyme, hemoglobin).
"""
import pytest
from pathlib import Path
from click.testing import CliRunner

from funcseek.cli import main
from tests.conftest import SIMILAR_IDS, DISSIMILAR_IDS


def test_build_db_outputs_exist(db_dir):
    assert (db_dir / 'esm2.parquet').exists()
    assert (db_dir / 'prostt5.parquet').exists()
    assert (db_dir / 'proteinbert.parquet').exists()
    assert (db_dir / 'projected.parquet').exists()


def test_build_index_outputs_exist(index_dir):
    assert (index_dir / 'funcseek.index').exists()
    assert (index_dir / 'protein_ids.npy').exists()


@pytest.mark.parametrize('query_uid', SIMILAR_IDS)
def test_query_adh_returns_other_adh_in_top3(query_uid, index_dir):
    """Querying one ADH isozyme should return the other two in the top 3."""
    runner = CliRunner()
    result = runner.invoke(main, [
        'query', '--uniprot-id', query_uid,
        '--index-dir', str(index_dir),
        '--k', '5',
        '--device', 'cuda',
    ])
    assert result.exit_code == 0, result.output

    # Parse hit IDs from output lines like "  1.  P07327 ...  cosine=0.9876"
    hits = []
    for line in result.output.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].rstrip('.').isdigit():
            hits.append(parts[1])

    top3 = hits[:3]
    other_adh = [uid for uid in SIMILAR_IDS if uid != query_uid]
    for uid in other_adh:
        assert uid in top3, (
            f'Expected {uid} in top-3 when querying {query_uid}, got: {top3}'
        )


@pytest.mark.parametrize('query_uid', SIMILAR_IDS)
def test_query_adh_dissimilar_not_top2(query_uid, index_dir):
    """Querying an ADH isozyme should not rank lysozyme or hemoglobin in top 2."""
    runner = CliRunner()
    result = runner.invoke(main, [
        'query', '--uniprot-id', query_uid,
        '--index-dir', str(index_dir),
        '--k', '5',
        '--device', 'cuda',
    ])
    assert result.exit_code == 0, result.output

    hits = []
    for line in result.output.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].rstrip('.').isdigit():
            hits.append(parts[1])

    top2 = hits[:2]
    for uid in DISSIMILAR_IDS:
        assert uid not in top2, (
            f'Unexpected: {uid} appeared in top-2 when querying {query_uid}: {top2}'
        )
