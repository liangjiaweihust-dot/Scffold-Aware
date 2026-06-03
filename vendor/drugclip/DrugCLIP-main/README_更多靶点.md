# 用 PDBBind 生成更多靶点 (pocket.lmdb)

当前 `all_pockets` = DUD-E (102) + PCBA (15) = **117** 个靶点。若已跑过 PDBBind 预处理，还可加入 **约 1.9 万** 个 PDBBind 口袋，使总靶点数达到 **1.9 万+**。

## 1. 从 PDBBind combine_set 生成 pocket.lmdb

**前提**：已解压 `pdbbind_2020_combineset.zip`，得到目录 `combine_set/`（每个子目录为 `<pdbid>/`，内含 `<pdbid>_pocket.pdb` 或 `<pdbid>_pocket6A.pdb`）。

```bash
cd /data/soft/DRUGCLIP/DrugCLIP-main

# 全量生成（约 1.9 万靶点，需 15–25 分钟）
python py_scripts/pdbbind_pocket_to_lmdb.py \
  --combine_set /data/soft/DRUGCLIP/combine_set \
  --output_dir /data/soft/DRUGCLIP/pdbbind_pockets

# 仅测试前 500 个
python py_scripts/pdbbind_pocket_to_lmdb.py \
  --combine_set /data/soft/DRUGCLIP/combine_set \
  --output_dir /data/soft/DRUGCLIP/pdbbind_pockets \
  --limit 500
```

输出目录结构：`pdbbind_pockets/pdbbind_<pdbid>/pocket.lmdb`（加 `pdbbind_` 前缀避免与 DUD-E 重名）。

## 2. 将 PDBBind 靶点并入 all_pockets

生成完成后，把 PDBBind 靶点链接到 `all_pockets`：

```bash
ALL=/data/soft/DRUGCLIP/all_pockets
PDB=/data/soft/DRUGCLIP/pdbbind_pockets
mkdir -p "$ALL"
for d in "$PDB"/*/; do
  name=$(basename "$d")
  [ ! -e "$ALL/$name" ] && ln -s "$d" "$ALL/$name"
done
echo "Total targets: $(ls -1 $ALL | wc -l)"
```

之后用 `--pocket-dir /data/soft/DRUGCLIP/all_pockets` 做批量预测即可得到更多靶点。

## 3. 后台全量生成（推荐）

```bash
cd /data/soft/DRUGCLIP/DrugCLIP-main
nohup python py_scripts/pdbbind_pocket_to_lmdb.py \
  --combine_set /data/soft/DRUGCLIP/combine_set \
  --output_dir /data/soft/DRUGCLIP/pdbbind_pockets \
  > /data/soft/DRUGCLIP/pdbbind_pocket.log 2>&1 &
# 查看进度
tail -f /data/soft/DRUGCLIP/pdbbind_pocket.log
```

跑完后执行上面第 2 步的 `for` 循环，再重新跑批量预测。

## 4. 参数说明

| 参数 | 说明 |
|------|------|
| `--combine_set` | PDBBind combine_set 目录路径 |
| `--output_dir` | 输出目录，下含 `pdbbind_<pdbid>/pocket.lmdb` |
| `--limit N` | 只处理前 N 个复合物（试跑用） |
| `--prefix` | 靶点目录前缀，默认 `pdbbind` |
