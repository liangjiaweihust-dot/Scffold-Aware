from __future__ import annotations

import numpy as np

from scaffold_aware_fishing.encoders.base import AbstractEncoder


class ChemBERTaEncoder(AbstractEncoder):
    name = "chemberta"

    def __init__(
        self,
        *,
        model_name: str = "DeepChem/ChemBERTa-77M-MLM",
        batch_size: int = 32,
        max_length: int = 512,
        device: str = "",
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = device

    def encode(self, smiles_list: list[str]) -> np.ndarray:
        import torch
        from transformers import AutoModel, AutoTokenizer

        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModel.from_pretrained(self.model_name).to(device)
        model.eval()
        out: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(smiles_list), self.batch_size):
                batch = smiles_list[i : i + self.batch_size]
                enc = tok(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                ids = enc["input_ids"].to(device)
                am = enc["attention_mask"].to(device)
                h = model(input_ids=ids, attention_mask=am).last_hidden_state[:, 0, :].cpu().numpy()
                out.append(h)
        return np.vstack(out) if out else np.zeros((0, 1), dtype=np.float64)
