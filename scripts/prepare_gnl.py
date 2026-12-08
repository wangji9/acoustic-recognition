"""Build frozen cross-sensor input tokens from public audio corpus folders."""

import argparse
import os
from pathlib import Path

from acoustic_recognition.gnl_data import prepare_audio


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    parser.add_argument("dataset",choices=("dcase2026","dcase2025","mimii_due"))
    parser.add_argument("--split",choices=("dev","eval"),default="dev")
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--all-normals",action="store_true")
    parser.add_argument("--beats-cache",type=Path)
    args=parser.parse_args()
    prepare_audio(Path(os.environ["ACOUSTIC_DATA_ROOT"]),args.cache,Path(__file__).resolve().parents[1],
                  args.dataset,args.split,args.workers,None if args.all_normals else 480,args.beats_cache)
