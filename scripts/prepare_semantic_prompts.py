"""Encode normal and abnormal acoustic hypotheses using the released CLAP text tower."""

import json
import argparse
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
ATTRIBUTES = ["A machine has a stable narrow harmonic tone.",
              "A rotating machine repeats its operating sound at a regular rate.",
              "The loudness of a running motor is rhythmically modulated.",
              "A machine emits sparse short impacts and clicks.",
              "A moving machine emits brief bursts of broadband energy.",
              "A steady sound from the same machine is audible in two microphones."]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acoustic-attributes",action="store_true")
    args=parser.parse_args()
    path = Path(os.environ["ACOUSTIC_FOUNDATION_ROOT"]) / "clap"
    tokenizer = AutoTokenizer.from_pretrained("roberta-base", cache_dir=str(path / "tokenizer"))
    model = ClapTextModelWithProjection.from_pretrained(path).eval().cuda()
    prompts = ATTRIBUTES if args.acoustic_attributes else NORMAL + ABNORMAL
    with torch.inference_mode():
        embeddings = model(**tokenizer(prompts, padding=True, return_tensors="pt").to("cuda")).text_embeds
    filename = "acoustic-attribute-prompts" if args.acoustic_attributes else "semantic-prompts"
    np.savez(path / (filename+".npz"), embeddings=embeddings.cpu().numpy())
    (path / (filename+".json")).write_text(json.dumps({"attributes":ATTRIBUTES} if args.acoustic_attributes else
                                                     {"normal":NORMAL,"abnormal":ABNORMAL},indent=2))
    print(f"Saved {len(prompts)} CLAP text prompts.")


if __name__ == "__main__":
    main()
