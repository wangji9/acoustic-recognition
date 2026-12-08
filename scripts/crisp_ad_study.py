"""Run matched CRISP-AD experiments under the existing normal-only Dev protocol."""

import argparse
import fcntl
import os
from pathlib import Path

from dev_paradigm_study import configs, report_rows
from five_paradigm_study import fits, fusions
from report_dev_iterations import report as export_diagnostics
from report_six_directions import save


ANCHOR="NA-BEATs-DomainContrastive-FrequencyKNN"
CYCLIC="Fusion-NA-BEATs-CyclicStereo-Density"
R2="R2-P1-NA-BEATs-DualCRCD"
R4="R4-P5-CRISP-AD-StructuredCounterfactual"
COMMON=dict(model="crisp_ad", feature="dcase2026_nabeats_seed0_segmentbands", paired_feature="stereo_cyclic_bands",
            channels="paired", epochs=80, early_stop_min_epochs=25, early_stop_patience=14,
            early_stop_relative_delta=.003, adapter_width=24, prototypes=6, batch_size=128, learning_rate=.001)


def variants():
    for number, context in (("R0","none"),("R1","near"),("R1f","freq"),("R1tf","both"),("R2","dual")):
        name=R2 if number=="R2" else f"{number}-P1-NA-BEATs-{context}-CRCD"
        yield name,dict(COMMON,context=context,score_weights=[1,0,0,0,0,0])
    ranked=dict(COMMON,context="dual",pair_rank=True,score_weights=[.4,.2,.4,0,0,0])
    yield "R3-P5-NA-BEATs-MechanicalPairwise",ranked
    yield "R3a-P5-NA-BEATs-ImpulseOnly",dict(ranked,effect_family=0)
    manifold=dict(ranked,structured=True,score_weights=[.2,.25,.25,.3,0,0])
    yield "R4a-P5-CRISP-AD-GlobalPrototype",dict(manifold,global_only=True)
    yield R4,manifold
    yield "R5-P1-CRISP-AD-AdaptationGap",dict(manifold,score_weights=[.2,.2,.2,.25,.15,0])
    yield "P3-CRISP-AD-AcousticConceptBottleneck",dict(manifold,concept_supervision=True,
          score_weights=[.2,.15,.2,.25,0,.2])
    for name,weight in (("FlowNLL",[1,0,0]),("Denoising",[0,1,0]),("Discrepancy",[0,0,1])):
        yield "P2-NA-BEATs-ConditionalFlowDiff-"+name,dict(COMMON,model="flow_diffusion",adapter_width=128,
              epochs=110,score_weights=weight)
    for policy in ("cheap","fixed","adaptive","full"):
        yield "P4-CRISP-AD-EvidenceRouting-"+policy,dict(manifold,routing=policy,route_budget=.4)
    gated=dict(manifold,context="gated",hard_normal=True)
    yield "U1-P1-NA-BEATs-ReliabilityGatedCRCD",dict(COMMON,context="gated",score_weights=[1,0,0,0,0,0])
    yield "U2-P2-NA-BEATs-FlowDiff-ConditionalTail",dict(COMMON,model="flow_diffusion",adapter_width=128,
          epochs=110,score_weights=[.5,0,.5],robust_tail=True)
    yield "U3-P3-CRISP-AD-CLAP-AttributeDistillation",dict(gated,concept_supervision=True,teacher_feature="clap",
          score_weights=[.2,.15,.2,.25,0,.2])
    yield "U4-P4-CRISP-AD-GatedEvidenceRouting",dict(gated,routing="adaptive",route_budget=.4)
    yield "U5-P5-CRISP-AD-SelectivePairedManifold",gated
    yield "U5d-P5-CRISP-AD-SelectivePairwiseDistillation",dict(gated,rank_distill=True)
    yield "U5m-P5-CRISP-AD-MechanicalResidualMoE",dict(gated,learn_mechanical_mix=True)
    yield "U6-CRISP-AD-ValidationPairwiseWeights",dict(gated,learn_score_weights=True)
    for target in (False,True):
        name="P5-NA-BEATs-ConditionalBandManifold-"+("TargetShrinkage" if target else "Shared")
        yield name,dict(model="conditional_tube",feature="dcase2026_nabeats_seed0_grid",channels="bands_rdp4",
                       prototypes=8,components=32,target_calibration=target)
    yield "P5-NA-BEATs-DomainStabilityWeightedBands",dict(model="local_knn",feature="dcase2026_nabeats_seed0_grid",
          channels="bands_rdp4",k=3,density_strength=.75,band_common_weight=.35,normal_band_reliability=True)


def fusion_specs():
    for name, members, weights in (
        ("R2f-P1-DualCRCD-FrequencyKNN",["D5-final-cosine-15","E6-rdp4-k3-s75",R2],[8,4,3]),
        ("R6-CRISP-AD-CyclicStereo-Fusion",["D5-final-cosine-15","E6-rdp4-k3-s75",
             "Control-CyclicSpectrum-StereoLocalDensity",R4],[6,3,3,1])):
        yield dict(name=name,members=members,weights=weights,normalization="iqr")


def followup_fusions():
    base=["D5-final-cosine-15","E6-rdp4-k3-s75","Control-CyclicSpectrum-StereoLocalDensity"]
    evidence={
        "P1": "U1-P1-NA-BEATs-ReliabilityGatedCRCD",
        "P2": "U2-P2-NA-BEATs-FlowDiff-ConditionalTail",
        "P3": "U3-P3-CRISP-AD-CLAP-AttributeDistillation",
        "P4": "U4-P4-CRISP-AD-GatedEvidenceRouting",
        "P5": "P5-NA-BEATs-ConditionalBandManifold-TargetShrinkage",
    }
    for family,branch in evidence.items():
        yield dict(name=f"R6-{family}-CyclicStereo-Complement",members=base+[branch],
                   weights=[6,3,3,2],normalization="iqr")
    yield dict(name="R6-Structured-Reliability-Consensus",members=base+list(evidence.values()),
               weights=[6,3,3,1,1,1,1,2],normalization="iqr")
    yield dict(name="R6-NormalStability-CyclicStereo",members=[base[0],
               "NA-BEATs-DomainBalanced-FrequencyKNN-Common35",base[2],"P5-NA-BEATs-DomainStabilityWeightedBands"],
               weights=[6,3,3,1],normalization="iqr")


def physical_controls():
    d5="D5-final-cosine-15"
    e6="E6-rdp4-k3-s75"
    views="NA-BEATs-DomainBalanced-FrequencyKNN-Common35"
    cyclic="Control-CyclicSpectrum-StereoLocalDensity"
    harmonic="HarmonicTrajectory-Coherent-BottleneckAE"
    for name,members,weights in (
        ("R6-Control-BalancedBands-CyclicStereo",[d5,views,cyclic],[2,1,1]),
        ("R6-Control-FrequencyConsensus-CyclicStereo",[d5,e6,views,cyclic],[4,1,1,2]),
        ("R6-Control-CyclicStereo-HarmonicTrajectory",[d5,e6,cyclic,harmonic],[6,3,3,1]),
    ):
        yield dict(name=name,members=members,weights=weights,normalization="iqr")
    for policy in ("fixed","adaptive","matched"):
        yield dict(name=f"R6-P4-BalancedFrequency-CyclicRoute-{policy}",members=[d5,views,cyclic],
                   weights=[2,1,1],normalization="iqr",method="route_"+policy,influence=.40)


def publish(root,report):
    with (report/".crisp-report.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        pending=report/".comparison.csv.pending"
        save(pending,report_rows(root,sorted(f.stem for f in (report/"configs").glob("*.toml"))))
        pending.replace(report/"comparison.csv")
        export_diagnostics(root,report)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--stage",choices=("context","pairing","structured","generative","routing","fusion","refinement","manifold","complements","controls","weighting","mechanics"),required=True)
    args=parser.parse_args()
    root=Path(os.environ["ACOUSTIC_RUN_ROOT"])/"dcase2026/dev"
    if args.stage in ("fusion","complements","controls"):
        generators={"fusion":fusion_specs,"complements":followup_fusions,"controls":physical_controls}
        specs=list(generators[args.stage]())
        configs(args.report,[(s["name"],dict(model="fusion",**{k:v for k,v in s.items() if k!="name"})) for s in specs])
        fusions(root,specs)
    else:
        prefixes={"context":("R0","R1","R2"),"pairing":("R3",),"structured":("R4","R5","P3"),
                  "generative":("P2",),"routing":("P4",),"refinement":("U1","U2","U3","U4","U5-","U5d"),
                  "weighting":("U6",),"manifold":("P5-",),"mechanics":("U5m",)}[args.stage]
        device="cpu" if args.stage=="manifold" else "cuda"
        fits(root,configs(args.report,[(n,c) for n,c in variants() if n.startswith(prefixes)]),args.workers,device)
    publish(root,args.report)
