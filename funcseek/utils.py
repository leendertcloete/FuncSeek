import gzip
import json
import urllib.request
import urllib.error
import urllib.parse
from pathlib import Path

import polars as pl


def read_fasta(fasta_path: Path) -> dict[str, str]:
    """Read a FASTA file (plain or gzipped) and return {protein_id: sequence}.

    Handles pipe-separated UniProt headers (>sp|Q6GZX4|001R_FRG3G) and
    plain headers (>protein_id description). Non-standard amino acids
    (U, Z, O, B) are replaced with X.
    """
    fasta_path = Path(fasta_path)

    open_fn = gzip.open if str(fasta_path).endswith('.gz') else open

    protein_ids = []
    sequences = []
    current_id = None
    current_seq = []

    with open_fn(fasta_path, 'rt') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                if current_id is not None:
                    sequences.append(''.join(current_seq))
                header = line[1:]
                # UniProt pipe format: sp|Q6GZX4|001R_FRG3G
                parts = header.split('|')
                if len(parts) >= 3:
                    current_id = parts[1]
                else:
                    current_id = header.split()[0]
                protein_ids.append(current_id)
                current_seq = []
            else:
                current_seq.append(line)

    if current_id is not None and current_seq:
        sequences.append(''.join(current_seq))

    # Normalise non-standard amino acids
    result = {}
    for pid, seq in zip(protein_ids, sequences):
        for aa in 'UZOB':
            seq = seq.replace(aa, 'X')
        result[pid] = seq

    return result


def fetch_uniprot_sequence(uniprot_id: str) -> tuple[str, str]:
    """Fetch sequence from UniProt REST API. Returns (protein_id, sequence).

    UniProtKB entries that have since been deleted/demerged (common for TrEMBL
    accessions dropped from reference proteomes) return HTTP 200 with an empty
    body from the .fasta endpoint. In that case we fall back to UniParc, which
    retains the sequence for every accession that ever existed.
    """
    url = f'https://rest.uniprot.org/uniprotkb/{uniprot_id}.fasta'
    try:
        with urllib.request.urlopen(url, timeout=15) as resp:
            text = resp.read().decode()
    except urllib.error.HTTPError as e:
        raise ValueError(f'UniProt ID {uniprot_id!r} not found (HTTP {e.code})') from e

    seqs = _parse_fasta_text(text)
    if seqs:
        pid, seq = next(iter(seqs.items()))
        return pid, seq

    # Inactive UniProtKB entry -> recover the sequence from UniParc.
    uniparc_url = (
        f'https://rest.uniprot.org/uniparc/search?'
        f'query={urllib.parse.quote(uniprot_id)}&fields=sequence&format=fasta&size=1'
    )
    try:
        with urllib.request.urlopen(uniparc_url, timeout=15) as resp:
            up_text = resp.read().decode()
    except urllib.error.HTTPError as e:
        raise ValueError(f'UniProt ID {uniprot_id!r} not found (HTTP {e.code})') from e

    up_seqs = _parse_fasta_text(up_text)
    if not up_seqs:
        raise ValueError(f'No sequence returned for UniProt ID {uniprot_id!r} (UniProtKB or UniParc)')
    _, seq = next(iter(up_seqs.items()))
    # Report the original queried accession, not the UPI, so downstream IDs match.
    return uniprot_id, seq


def fetch_pdb_sequence(pdb_id: str, chain: str | None = None) -> tuple[str, str]:
    """Fetch sequence(s) from RCSB PDB FASTA endpoint. Returns (entity_id, sequence).

    chain: single-letter chain ID (e.g. 'A'). If the entry has multiple polymer
    entities and chain is not given, raises ValueError listing available chains.
    """
    url = f'https://www.rcsb.org/fasta/entry/{pdb_id.upper()}'
    try:
        with urllib.request.urlopen(url, timeout=15) as resp:
            text = resp.read().decode()
    except urllib.error.HTTPError as e:
        raise ValueError(f'PDB ID {pdb_id!r} not found (HTTP {e.code})') from e

    # Header format: >4HHB_1|Chains A, C|...|...
    entries = {}   # entity_label -> (chain_letters, sequence)
    current_header = None
    current_seq = []
    for line in text.splitlines():
        if line.startswith('>'):
            if current_header is not None:
                entries[current_header[0]] = (current_header[1], ''.join(current_seq))
            parts = line[1:].split('|')
            entity_label = parts[0].strip()
            chain_part = parts[1].strip() if len(parts) > 1 else ''
            # "Chains A, C" or "Chain A" -> extract letter tokens
            chain_letters = [t.strip().rstrip(',') for t in chain_part.split()
                             if len(t.strip().rstrip(',')) == 1 and t.strip().rstrip(',').isalpha()]
            current_header = (entity_label, chain_letters)
            current_seq = []
        else:
            current_seq.append(line.strip())
    if current_header is not None and current_seq:
        entries[current_header[0]] = (current_header[1], ''.join(current_seq))

    if not entries:
        raise ValueError(f'No polymer sequences returned for PDB ID {pdb_id!r}')

    if chain is None:
        if len(entries) == 1:
            label, (chains, seq) = next(iter(entries.items()))
        else:
            summary = ', '.join(
                f'{label} (chains {", ".join(ch) or "?"})' for label, (ch, _) in entries.items()
            )
            raise ValueError(
                f'PDB {pdb_id.upper()} has multiple polymer entities: {summary}\n'
                f'Specify a chain with --chain (e.g. --chain A)'
            )
    else:
        chain = chain.upper()
        matches = [(label, seq) for label, (chains, seq) in entries.items() if chain in chains]
        if not matches:
            available = ', '.join(
                f'{label}:{", ".join(ch)}' for label, (ch, _) in entries.items()
            )
            raise ValueError(
                f'Chain {chain!r} not found in PDB {pdb_id.upper()}. '
                f'Available: {available}'
            )
        label, seq = matches[0]

    for aa in 'UZOB':
        seq = seq.replace(aa, 'X')
    return label, seq


def _parse_fasta_text(text: str) -> dict[str, str]:
    """Parse raw FASTA text into {protein_id: sequence}."""
    result = {}
    current_id = None
    current_seq = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith('>'):
            if current_id is not None:
                result[current_id] = ''.join(current_seq)
            header = line[1:]
            parts = header.split('|')
            current_id = parts[1] if len(parts) >= 3 else header.split()[0]
            current_seq = []
        else:
            current_seq.append(line)
    if current_id is not None and current_seq:
        result[current_id] = ''.join(current_seq)
    return result


def fetch_pdb_ids_for_uniprot(uniprot_ids: list[str],
                              batch_size: int = 20) -> dict[str, list[str]]:
    """Fetch associated PDB IDs for a list of UniProt accessions.

    Queries the UniProt REST API in batches of batch_size.
    Returns {uniprot_id: [pdb_id, ...]} — empty list if no PDB entries.
    """
    result = {uid: [] for uid in uniprot_ids}
    ids = list(uniprot_ids)

    for i in range(0, len(ids), batch_size):
        batch = ids[i:i + batch_size]
        query = ' OR '.join(f'accession:{uid}' for uid in batch)
        params = urllib.parse.urlencode({
            'query':  query,
            'fields': 'accession,xref_pdb',
            'format': 'json',
            'size':   batch_size,
        })
        url = f'https://rest.uniprot.org/uniprotkb/search?{params}'
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                data = json.loads(resp.read())
        except urllib.error.URLError as e:
            raise RuntimeError(f'UniProt batch fetch failed: {e}') from e

        for entry in data.get('results', []):
            uid = entry.get('primaryAccession', '')
            if uid not in result:
                continue
            pdb_ids = [
                ref['id']
                for ref in entry.get('uniProtKBCrossReferences', [])
                if ref.get('database') == 'PDB'
            ]
            result[uid] = pdb_ids

    return result


def embeddings_to_df(protein_ids: list, embeddings_matrix) -> pl.DataFrame:
    """Convert protein ID list + numpy embedding matrix to a polars DataFrame."""
    import numpy as np
    embeddings_matrix = np.asarray(embeddings_matrix, dtype=np.float32)
    n_dims = embeddings_matrix.shape[1]
    data = {'protein_id': protein_ids}
    for i in range(n_dims):
        data[f'dim_{i}'] = embeddings_matrix[:, i]
    return pl.DataFrame(data)
