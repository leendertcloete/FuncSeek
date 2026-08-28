"""
Session-scoped fixtures: fetch sequences from UniProt, run build-db + build-index once.

Test proteins:
  Similar (EC 1.1.1.1 - alcohol dehydrogenase):
    P07327  ADH1A_HUMAN
    P00325  ADH1B_HUMAN
    P00326  ADH1C_HUMAN
  Dissimilar:
    P61626  LYSC_HUMAN  (EC 3.2.1.17 - lysozyme)
    P69905  HBA_HUMAN   (hemoglobin alpha, no EC)
"""
import pytest
from pathlib import Path
from click.testing import CliRunner

from funcseek.utils import fetch_uniprot_sequence
from funcseek.cli import main

SIMILAR_IDS    = ['P07327', 'P00325', 'P00326']
DISSIMILAR_IDS = ['P61626', 'P69905']
TEST_IDS       = SIMILAR_IDS + DISSIMILAR_IDS


@pytest.fixture(scope='session')
def test_fasta(tmp_path_factory):
    fasta = tmp_path_factory.mktemp('fixtures') / 'test.fasta'
    lines = []
    for uid in TEST_IDS:
        pid, seq = fetch_uniprot_sequence(uid)
        lines.append(f'>{pid}\n{seq}\n')
    fasta.write_text(''.join(lines))
    return fasta


@pytest.fixture(scope='session')
def db_dir(tmp_path_factory, test_fasta):
    out = tmp_path_factory.mktemp('db')
    runner = CliRunner()
    result = runner.invoke(main, [
        'build-db', str(test_fasta),
        '--output-dir', str(out),
        '--device', 'cuda',
    ], catch_exceptions=False)
    return out


@pytest.fixture(scope='session')
def index_dir(db_dir):
    runner = CliRunner()
    result = runner.invoke(main, [
        'build-index', str(db_dir / 'projected.parquet'),
        '--output-dir', str(db_dir),
    ])
    assert result.exit_code == 0, result.output
    return db_dir
