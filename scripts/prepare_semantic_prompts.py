"""Encode normal and abnormal acoustic hypotheses using the released CLAP text tower."""

import json
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, ClapTextModelWithProjection


NORMAL = ["The machine operates smoothly with a stable rotational sound.",
          "A machine produces a consistent harmonic hum.", "Regular periodic vibration of a working machine.",
          "Steady mechanical operation with stable rhythm."]
ABNORMAL = ["Irregular impacts and intermittent rattling of a machine.",
            "A machine makes unusual friction and scraping sounds.", "Unstable harmonic modulation of a machine.",
            "Abrupt mechanical clicks and uneven vibration."]


def main():
    path = Path(os.environ["ACOUSTIC_FOUNDATION_ROOT"]) / "clap"
    tokenizer = AutoTokenizer.from_pretrained("roberta-base", cache_dir=str(path / "tokenizer"))
    model = ClapTextModelWithProjection.from_pretrained(path).eval().cuda()
    prompts = NORMAL + ABNORMAL
    with torch.inference_mode():
        embeddings = model(**tokenizer(prompts, padding=True, return_tensors="pt").to("cuda")).text_embeds
    np.savez(path / "semantic-prompts.npz", embeddings=embeddings.cpu().numpy())
    (path / "semantic-prompts.json").write_text(json.dumps({"normal": NORMAL, "abnormal": ABNORMAL}, indent=2))
    print("Saved eight CLAP text hypotheses.")


if __name__ == "__main__":
    main()
