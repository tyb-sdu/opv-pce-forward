"""Derive two molecular graphs by pruning terminal saturated carbon side chains."""
from collections import deque
from pathlib import Path
import json

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

root = Path(__file__).resolve().parent
source = root.parent / "cdk" / "molecule_index.tsv"
depths = (1, 3)

def prune(smiles, depth):
    original = Chem.MolFromSmiles(smiles)
    assert original is not None and original.GetNumAtoms() > 0
    size = original.GetNumAtoms()
    neighbors = [set(atom.GetNeighbors()[j].GetIdx() for j in range(atom.GetDegree()))
                 for atom in original.GetAtoms()]
    protected = {a.GetIdx() for a in original.GetAtoms()
                 if a.GetAtomicNum()!=6 or a.GetIsAromatic() or a.IsInRing()
                 or a.GetFormalCharge()!=0 or a.GetIsotope()!=0
                 or any(b.GetBondType()!=Chem.BondType.SINGLE for b in a.GetBonds())}
    distance = [size+1]*size
    queue = deque(sorted(protected))
    for atom in protected:
        distance[atom] = 0
    while queue:
        atom = queue.popleft()
        for partner in neighbors[atom]:
            if distance[partner]>distance[atom]+1:
                distance[partner]=distance[atom]+1
                queue.append(partner)
    # Restrict pruning to connected components that have a recognizable backbone.
    pending = deque(i for i,n in enumerate(neighbors) if len(n)==1 and depth<distance[i]<=size)
    removed = set()
    while pending:
        i = pending.popleft()
        if i in removed or i in protected or len(neighbors[i]) != 1:
            continue
        (j,) = neighbors[i]
        removed.add(i)
        neighbors[i].discard(j)
        neighbors[j].discard(i)
        if len(neighbors[j])==1 and depth<distance[j]<=size:
            pending.append(j)
    assert removed.isdisjoint(protected)
    edited = Chem.RWMol(original)
    for i in sorted(removed,reverse=True):
        edited.RemoveAtom(i)
    Chem.SanitizeMol(edited)
    Chem.AssignStereochemistry(edited,cleanIt=True,force=True)
    return Chem.MolToSmiles(edited,canonical=True,isomericSmiles=True), len(removed)

# Ring atoms and saturated linkers connecting two rings survive even at depth 1.
toy, removed=prune("CCCCCCc1ccc(CCCc2ccccc2)cc1",1)
assert removed==5 and Chem.MolFromSmiles(toy).GetRingInfo().NumRings()==2
assert prune("CCCCCC",1)[1]==0
records = [line.rstrip("\n").split("\t", 1) for line in source.open()]
assert [int(x[0]) for x in records] == list(range(len(records))) and len(records)==1297
generator = rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=1024,includeChirality=True)
stats={}
for depth in depths:
    molecules=[]
    deletions=[]
    vectors=[]
    for i,smiles in records:
        out,count=prune(smiles,depth)
        molecules.append(out)
        deletions.append(count)
        parsed=Chem.MolFromSmiles(out)
        assert parsed is not None
        vectors.append(generator.GetFingerprintAsNumPy(parsed))
    bits=np.stack(vectors)
    assert bits.shape==(len(records),1024) and bits.any(axis=1).all()
    out_file=root / f"cores_{depth}.tsv"
    out_file.write_text("".join(f"{i}\t{s}\n" for i,s in enumerate(molecules)),encoding="utf-8")
    np.save(root/f"morgan_{depth}.npy",bits)
    stats[depth]={"unique_canonical_cores":len(set(molecules)),"structures_trimmed":sum(x>0 for x in deletions),
                  "median_removed_carbons":float(np.median(deletions)),
                  "max_removed_carbons":max(deletions)}
(root/"structure_audit.json").write_text(json.dumps(stats,indent=2))
print("Generated structure representations",stats,flush=True)
