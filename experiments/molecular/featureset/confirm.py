"""Confirm full specifications with locked ExtraTrees settings."""
from pathlib import Path
import pandas as pd
import features as f
from features import OUT, STANDARD

ROLES = ["Morgan","Chemprop","Joint"]
def anchors():
    f.inner_partitions(refine=True)
    todo = [(r,extras,"none") for r in ROLES for extras in ("",STANDARD,STANDARD+"X",STANDARD+"R")]
    todo += [(r,STANDARD,skip) for r in ROLES for skip in ("flags","spin","heat","film","blend","solvent","ratio","additive")]
    todo += [(r,STANDARD,"none") for r in ("MorganD_ChemA","ChemD_MorganA","process_only")]
    todo += [(r,STANDARD[:-1],"none") for r in ROLES]
    todo += [(r,"MLAV","none") for r in ROLES]
    f.batch(todo,240,"anchors.csv",workers=12)

if __name__ == "__main__":
    anchors()
