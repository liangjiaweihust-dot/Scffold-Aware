#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量：从含 id, smiles 的 CSV 中读取化合物，对每个化合物预测 top-k 可结合蛋白，
每个化合物的结果保存为单独 CSV，文件名为化合物 id，所有 CSV 放在指定子文件夹。
CSV 列：rank, target, score。

与官方 Molecular Retrieval 的关系（参见 DeepWiki 6.2 Molecular Retrieval）：
- 官方 retrieval：给定一个 pocket.lmdb + mols.lmdb，对分子库按与口袋的相似度排序。
- 本脚本做「逆检索」：给定一个分子（SMILES）+ 多个靶点 pocket，对靶点按与分子的相似度排序。
- 使用同一 DrugCLIP 嵌入与余弦相似度；输入格式与 retrieval 一致（mols: atoms/coordinates/smi；pocket: pocket_atoms/pocket_coordinates/pocket）。

用法:
  cd /data/soft/DRUGCLIP/DrugCLIP-main
  python batch_predict_targets.py ./data --user-dir ./unimol --path ../checkpoint_best.pt \\
      --task drugclip --arch drugclip --pocket-dir ../protein/DUD-E/raw/all \\
      --compounds-csv ../compounds_3281_id_smiles.csv --output-dir ../compound_predictions --top-k 500
  测试前几条: 加 --limit 5
"""
import argparse
import os
import re
import sys
import tempfile

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from unicore import checkpoint_utils, options
from unicore import tasks
import unicore

from py_scripts.smiles_to_lmdb import smiles_to_mol_data, write_single_mol_lmdb


def sanitize_filename(id_str):
    """使化合物 id 可作为文件名：去掉或替换非法字符。"""
    s = str(id_str).strip()
    for c in r'\/:*?"<>|':
        s = s.replace(c, "_")
    s = s[:200] or "compound"
    return s


def parse_args():
    parser = options.get_validation_parser()
    parser.add_argument("--compounds-csv", type=str, required=True,
                        help="CSV with compound list (see --id-column and --smiles-column)")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Folder to save one CSV per compound, filename = compound id")
    parser.add_argument("--id-column", type=str, default="id",
                        help="CSV column name for compound id (default: id)")
    parser.add_argument("--smiles-column", type=str, default="smiles",
                        help="CSV column name for SMILES (default: smiles)")
    parser.add_argument("--pocket-dir", type=str, default=None,
                        help="Directory with one subdir per target, each with pocket.lmdb")
    parser.add_argument("--top-k", type=int, default=500,
                        help="Number of top binding proteins per compound")
    parser.add_argument("--limit", type=int, default=None,
                        help="If set, only process first N compounds (for testing)")
    options.add_model_args(parser)
    args = options.parse_args_and_arch(parser)
    if not getattr(args, "data", None):
        args.data = "./data"
    return args


def _pocket_lmdb_path(pocket_dir, name):
    """DUD-E 用 pocket.lmdb，PCBA 用 pockets.lmdb，任选其一存在即可。"""
    for f in ("pocket.lmdb", "pockets.lmdb"):
        p = os.path.join(pocket_dir, name, f)
        if os.path.isfile(p):
            return p
    return None


def load_pocket_embeddings(task, model, pocket_dir, use_cuda):
    """一次性加载所有靶点口袋的嵌入。返回 (pocket_reps, pocket_names)。"""
    subdirs = [
        d for d in os.listdir(pocket_dir)
        if os.path.isdir(os.path.join(pocket_dir, d))
        and _pocket_lmdb_path(pocket_dir, d) is not None
    ]
    subdirs = sorted(subdirs)
    pocket_embs, pocket_names = [], []
    for name in tqdm(subdirs, desc="Loading pocket embeddings"):
        pocket_path = _pocket_lmdb_path(pocket_dir, name)
        try:
            pocket_dataset = task.load_pockets_dataset(pocket_path)
            pocket_loader = torch.utils.data.DataLoader(
                pocket_dataset, batch_size=1, collate_fn=pocket_dataset.collater
            )
            sample = next(iter(pocket_loader))
            if use_cuda:
                sample = unicore.utils.move_to_cuda(sample)
            dist = sample["net_input"]["pocket_src_distance"]
            et = sample["net_input"]["pocket_src_edge_type"]
            st = sample["net_input"]["pocket_src_tokens"]
            pocket_padding_mask = st.eq(model.pocket_model.padding_idx)
            pocket_x = model.pocket_model.embed_tokens(st)
            n_node = dist.size(-1)
            gbf_feature = model.pocket_model.gbf(dist, et)
            gbf_result = model.pocket_model.gbf_proj(gbf_feature)
            graph_attn_bias = gbf_result.permute(0, 3, 1, 2).contiguous().view(-1, n_node, n_node)
            pocket_outputs = model.pocket_model.encoder(
                pocket_x, padding_mask=pocket_padding_mask, attn_mask=graph_attn_bias
            )
            pocket_encoder_rep = pocket_outputs[0][:, 0, :]
            pocket_emb = model.pocket_project(pocket_encoder_rep)
            pocket_emb = pocket_emb / pocket_emb.norm(dim=-1, keepdim=True)
            pocket_emb = pocket_emb.detach().cpu().numpy()
            pocket_embs.append(pocket_emb)
            pocket_names.append(name)
        except Exception:
            continue
    if not pocket_embs:
        return None, None
    return np.concatenate(pocket_embs, axis=0), pocket_names


def main():
    args = parse_args()
    args.cpu = False
    args.fp16 = getattr(args, "fp16", True)
    use_cuda = torch.cuda.is_available() and not args.cpu
    if use_cuda:
        torch.cuda.set_device(getattr(args, "device_id", 0))

    if not args.pocket_dir or not os.path.isdir(args.pocket_dir):
        print("--pocket-dir must be a directory. Exiting.")
        sys.exit(1)
    if not os.path.isfile(args.compounds_csv):
        print("--compounds-csv file not found. Exiting.")
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)

    # 加载任务与模型（一次）
    task = tasks.setup_task(args)
    model = task.build_model(args)
    state = checkpoint_utils.load_checkpoint_to_cpu(args.path)
    model.load_state_dict(state["model"], strict=False)
    if args.fp16:
        model.half()
    if use_cuda:
        model.cuda()
    model.eval()

    # 加载所有口袋嵌入（一次）
    pocket_reps, pocket_names = load_pocket_embeddings(task, model, args.pocket_dir, use_cuda)
    if pocket_reps is None:
        print("No valid pockets in --pocket-dir. Exiting.")
        sys.exit(1)
    top_k = min(args.top_k, len(pocket_names))

    # 读取化合物表
    id_col = getattr(args, "id_column", "id")
    smi_col = getattr(args, "smiles_column", "smiles")
    df = pd.read_csv(args.compounds_csv)
    if id_col not in df.columns or smi_col not in df.columns:
        print(f"CSV must have columns: {id_col!r}, {smi_col!r}. Found: {list(df.columns)}. Exiting.")
        sys.exit(1)
    df = df[[id_col, smi_col]].dropna(subset=[smi_col])
    if getattr(args, "limit", None) is not None:
        df = df.head(args.limit)
    compounds = list(zip(df[id_col].astype(str), df[smi_col].astype(str)))

    tmpdir = tempfile.mkdtemp(prefix="drugclip_batch_")
    failed = 0
    for idx, (cid, smiles) in enumerate(tqdm(compounds, desc="Compounds")):
        smiles = smiles.strip()
        if not smiles:
            failed += 1
            continue
        try:
            data = smiles_to_mol_data(smiles, num_confs=5)
        except Exception:
            failed += 1
            continue
        mol_lmdb_path = os.path.join(tmpdir, f"mol_{idx}.lmdb")
        try:
            write_single_mol_lmdb(data, mol_lmdb_path)
        except Exception:
            failed += 1
            continue
        try:
            mol_reps, _ = task.encode_mols_once(
                model, mol_lmdb_path, tmpdir, "atoms", "coordinates"
            )
        except Exception:
            failed += 1
            continue
        mol_emb = mol_reps[0:1]
        scores = (mol_emb @ pocket_reps.T).squeeze(0)
        order = np.argsort(scores)[::-1][:top_k]
        rows = [
            {"rank": i, "target": pocket_names[idx], "score": float(scores[idx])}
            for i, idx in enumerate(order, 1)
        ]
        out_df = pd.DataFrame(rows)
        safe_id = sanitize_filename(cid)
        out_path = os.path.join(args.output_dir, f"{safe_id}.csv")
        out_df.to_csv(out_path, index=False)
        try:
            os.remove(mol_lmdb_path)
        except Exception:
            pass

    try:
        os.rmdir(tmpdir)
    except Exception:
        pass
    print(f"Done. Wrote {len(compounds) - failed} CSVs to {args.output_dir}. Failed: {failed}.")


if __name__ == "__main__":
    main()
