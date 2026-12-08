"""Compare static, velocity and local-geometric backends with a frozen BEATs input."""

import argparse
import os
from pathlib import Path

from dev_paradigm_study import configs
from five_paradigm_study import fits
from crisp_ad_study import publish


def candidates():
    common=dict(model="normality_geometry",feature="beats_segments",channels="paired",components=40,
                prototypes=8,tangent_dim=6,k=5)
    for name,mode,weights in (
        ("kNN","knn",[]),("Mahalanobis","mahalanobis",[]),("GlobalVelocity","velocity",[]),
        ("LocalPosition","local",[1,0,0]),("LocalPosition-Tangent","local",[2,1,0]),
        ("LocalPosition-Tangent-Relation","local",[2,1,1]),
        ("Cosine-kNN","cosine",[]),("Cosine-LocalTangent-Residual","geometry_residual",[0,1,.4]),
    ):
        yield "G1-BEATs-"+name,dict(common,geometry_score=mode,geometry_weights=weights)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    root=Path(os.environ["ACOUSTIC_RUN_ROOT"])/"dcase2026/dev"
    fits(root,configs(args.report,candidates()),args.workers)
    publish(root,args.report)
