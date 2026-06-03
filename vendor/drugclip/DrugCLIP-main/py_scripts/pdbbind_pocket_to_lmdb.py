#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从 PDBBind combine_set 的 pocket PDB 生成 DrugCLIP 所需的 pocket.lmdb，
每个复合物一个靶点目录，可与 DUD-E/PCBA 合并用于靶点预测。

PDBBind 结构: combine_set/<pdbid>/<pdbid>_pocket.pdb 或 <pdbid>_pocket6A.pdb
输出: <output_dir>/pdbbind_<pdbid>/pocket.lmdb（加 pdbbind_ 前缀避免与 DUD-E 重名）

用法:
  python py_scripts/pdbbind_pocket_to_lmdb.py \\
    --combine_set /path/to/combine_set \\
    --output_dir /path/to/pdbbind_pockets \\
    [--limit N]
"""
import argparse
import os
import pickle

import lmdb
import numpy as np
from tqdm import tqdm


def read_pocket_pdb(pdb_path):
    """读取 pocket PDB（仅 ATOM 行），返回 pocket_atoms (atom_name 列表), pocket_coordinates (list of (3,) 供 np.stack)."""
    atom_type = []
    coords_list = []
    with open(pdb_path) as f:
        for line in f:
            if line.startswith("ATOM ") or line.startswith("HETATM"):
                try:
                    # PDB: columns 12-15 atom name, 30-37 x, 38-45 y, 46-53 z
                    name = line[12:16].strip()
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                    atom_type.append(name)
                    coords_list.append(np.array([x, y, z], dtype=np.float32))
                except (ValueError, IndexError):
                    continue
    if not atom_type:
        return None, None
    return atom_type, coords_list


def write_pocket_lmdb(pocket_atoms, pocket_coordinates, pocket_id, lmdb_path):
    """写入单条 pocket 到 LMDB。"""
    entry = {
        "pocket": pocket_id,
        "pocket_atoms": pocket_atoms,
        "pocket_coordinates": pocket_coordinates,
    }
    os.makedirs(os.path.dirname(lmdb_path) or ".", exist_ok=True)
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
        txn.put("0".encode("ascii"), pickle.dumps(entry))
    env.close()


def main():
    parser = argparse.ArgumentParser(description="PDBBind pocket PDB -> pocket.lmdb")
    parser.add_argument(
        "--combine_set",
        type=str,
        required=True,
        help="Path to PDBBind combine_set directory (e.g. .../combine_set)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory: output_dir/pdbbind_<pdbid>/pocket.lmdb",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="If set, only process first N complexes (for testing)",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="pdbbind",
        help="Prefix for target folder name (default: pdbbind -> pdbbind_2h2h)",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip complexes that already have output_dir/pdbbind_<pdbid>/pocket.lmdb",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.combine_set):
        print("combine_set path is not a directory:", args.combine_set)
        return

    subdirs = [
        d
        for d in os.listdir(args.combine_set)
        if os.path.isdir(os.path.join(args.combine_set, d))
    ]
    subdirs = sorted(subdirs)
    if args.limit is not None:
        subdirs = subdirs[: args.limit]

    os.makedirs(args.output_dir, exist_ok=True)
    ok, skip = 0, 0
    for pdbid in tqdm(subdirs, desc="PDBBind pockets"):
        target_name = f"{args.prefix}_{pdbid}"
        out_sub = os.path.join(args.output_dir, target_name)
        lmdb_path = os.path.join(out_sub, "pocket.lmdb")
        if args.skip_existing and os.path.isfile(lmdb_path):
            skip += 1
            continue
        base = os.path.join(args.combine_set, pdbid)
        # 优先 6A 口袋，否则用 pocket.pdb
        for name in (f"{pdbid}_pocket6A.pdb", f"{pdbid}_pocket.pdb"):
            pdb_path = os.path.join(base, name)
            if not os.path.isfile(pdb_path):
                continue
            pocket_atoms, pocket_coords = read_pocket_pdb(pdb_path)
            if pocket_atoms is None or len(pocket_atoms) == 0:
                skip += 1
                break
            try:
                write_pocket_lmdb(
                    pocket_atoms,
                    pocket_coords,
                    pocket_id=target_name,
                    lmdb_path=lmdb_path,
                )
                ok += 1
            except Exception:
                skip += 1
            break
        else:
            skip += 1

    print(f"Done. Wrote {ok} pocket.lmdb under {args.output_dir}. Skipped: {skip}.")


if __name__ == "__main__":
    main()
