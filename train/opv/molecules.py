"""Molecule preparation uses only the SMILES in the workbooks."""
from functools import lru_cache

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from .data import SMILES


@lru_cache(maxsize=None)
def molecule(raw):
    mol = Chem.MolFromSmiles(raw)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError("Invalid SMILES")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return mol


def canonical(rows):
    @lru_cache(maxsize=None)
    def convert(raw):
        return Chem.MolToSmiles(molecule(raw), canonical=True, isomericSmiles=True)

    return np.column_stack([rows[col].str.strip().map(convert).to_numpy() for col in SMILES])


def morgan(rows):
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=True)

    @lru_cache(maxsize=None)
    def bits(raw):
        return fp.GetFingerprintAsNumPy(molecule(raw))

    return np.column_stack([np.stack(rows[col].str.strip().map(bits)) for col in SMILES])
