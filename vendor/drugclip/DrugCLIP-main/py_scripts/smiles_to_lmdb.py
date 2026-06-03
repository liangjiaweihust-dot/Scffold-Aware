"""
从单个 SMILES 生成 DrugCLIP 所需的单分子 LMDB（atoms, coordinates, smi）。
用于 predict_target_from_smiles.py。
"""
import argparse
import os
import pickle
import tempfile

import lmdb
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem


def smiles_to_mol_data(smiles, num_confs=5):
    """SMILES -> RDKit mol with 3D conformers -> dict with atoms, coordinates, smi.
    保留氢原子：pipeline 的 RemoveHydrogenDataset 会统一去掉 H，atoms 与 coordinates 需同长（含 H）。
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    mol = Chem.AddHs(mol)
    try:
        AllChem.EmbedMultipleConfs(
            mol, numConfs=num_confs, numThreads=1,
            pruneRmsThresh=1.0, maxAttempts=5000, useRandomCoords=False
        )
        if mol.GetNumConformers() == 0:
            AllChem.Compute2DCoords(mol)
            coords = [np.array(mol.GetConformer(0).GetPositions(), dtype=np.float32)]
        else:
            try:
                AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=1)
            except Exception:
                pass
            coords = [
                np.array(mol.GetConformer(i).GetPositions(), dtype=np.float32)
                for i in range(mol.GetNumConformers())
            ]
    except Exception:
        AllChem.Compute2DCoords(mol)
        coords = [np.array(mol.GetConformer(0).GetPositions(), dtype=np.float32)]
    # 含 H 的 atoms/coordinates，与 pipeline RemoveHydrogenDataset 一致
    atoms = [a.GetSymbol() for a in mol.GetAtoms()]
    return {
        "atoms": atoms,
        "coordinates": coords,
        "smi": smiles,
    }


def write_single_mol_lmdb(data_dict, lmdb_path):
    """将单分子 data_dict 写入 LMDB（单条，key='0'）。"""
    os.makedirs(os.path.dirname(os.path.abspath(lmdb_path)) or ".", exist_ok=True)
    env = lmdb.open(
        lmdb_path,
        subdir=False,
        readonly=False,
        lock=False,
        readahead=False,
        meminit=False,
        max_readers=64,
        map_size=1024 * 1024 * 100,
    )
    with env.begin(write=True) as txn:
        txn.put("0".encode("ascii"), pickle.dumps(data_dict))
    env.close()


def main():
    parser = argparse.ArgumentParser(description="Convert one SMILES to single-molecule LMDB")
    parser.add_argument("--smiles", type=str, required=True, help="SMILES string")
    parser.add_argument("--output", type=str, default="single_mol.lmdb", help="Output LMDB path")
    parser.add_argument("--num_confs", type=int, default=5, help="Number of 3D conformers")
    args = parser.parse_args()
    data = smiles_to_mol_data(args.smiles, num_confs=args.num_confs)
    write_single_mol_lmdb(data, args.output)
    print(f"Wrote 1 molecule to {args.output}")


if __name__ == "__main__":
    main()
