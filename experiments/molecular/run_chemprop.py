"""Train fresh Chemprop molecular encoders and compare with the frozen Morgan feature route."""
from functools import lru_cache
import json
import socket
import sys
import time

from chemprop import __version__ as chemprop_version, featurizers, models, nn
from chemprop.data.collate import BatchMolGraph
import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import train_test_split
import torch

from prepare import RUN, SEED, base, extra_trees_params, fit_context, scores, write_json

HIDDEN_SIZE = 128
DEPTH = 3
CHECKPOINTS = (8, 16, 24, 32, 40)
BATCH_SIZE = 128

@lru_cache(maxsize=None)
def graph(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or not molecule.GetNumAtoms():
        raise ValueError("Invalid or empty molecule in prepared input")
    return featurizers.SimpleMoleculeMolGraphFeaturizer()(molecule)

def molecular_batch(smiles_list, device):
    batch = BatchMolGraph([graph(s) for s in smiles_list])
    batch.to(device)
    return batch

def make_model(process_size):
    message_passing = nn.MulticomponentMessagePassing(
        blocks=[nn.BondMessagePassing(d_h=HIDDEN_SIZE, depth=DEPTH) for _ in range(2)],
        n_components=2,
    )
    head = nn.RegressionFFN(
        input_dim=2 * HIDDEN_SIZE + process_size, hidden_dim=192, n_layers=2, dropout=0.10,
    )
    return models.MulticomponentMPNN(message_passing, nn.MeanAggregation(), head)

def grouped_inputs(smiles):
    return tuple(np.unique(column, return_inverse=True) for column in smiles.T)

def role_concatenation(model, by_role, positions, device):
    vectors = []
    for block, (smiles, indices) in zip(model.message_passing.blocks, by_role, strict=True):
        unique_ids, lookup = np.unique(indices[positions], return_inverse=True)
        batched = molecular_batch(smiles[unique_ids], device)
        pooled = model.agg(block(batched), batched.batch)
        vectors.append(pooled[torch.as_tensor(lookup, device=device)])
    return torch.cat(vectors, dim=1)

@torch.inference_mode()
def structure_vectors(model, smiles, device):
    model.eval()
    encoded = []
    for block, (structures, inverse) in zip(
        model.message_passing.blocks, grouped_inputs(smiles), strict=True
    ):
        chunks = []
        for start in range(0, len(structures), BATCH_SIZE):
            graph_batch = molecular_batch(structures[start:start + BATCH_SIZE], device)
            chunks.append(model.agg(block(graph_batch), graph_batch.batch).cpu().numpy())
        encoded.append(np.concatenate(chunks, axis=0)[inverse])
    result = np.concatenate(encoded, axis=1)
    assert result.shape == (len(smiles), 2 * HIDDEN_SIZE) and np.isfinite(result).all()
    return result

def fit_extra(process_fit, embedding_fit, y_fit, process_query, embedding_query):
    # Keep the previous process transformer and ExtraTrees settings for both arms.
    varying = np.ptp(embedding_fit, axis=0) != 0
    assert varying.any()
    fit = np.column_stack((process_fit, embedding_fit[:, varying]))
    query = np.column_stack((process_query, embedding_query[:, varying]))
    estimator = ExtraTreesRegressor(**extra_trees_params()).fit(fit, y_fit)
    return estimator.predict(query), estimator, varying

def train_encoder(smiles, x, y, epochs, device, phase, checkpoint=None):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = make_model(x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    batches = (len(y) + BATCH_SIZE - 1) // BATCH_SIZE
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(CHECKPOINTS) * batches, eta_min=0.00012,
    )
    by_role = grouped_inputs(smiles)
    for structures, _ in by_role:
        for s in structures:
            graph(s)
    x_device = torch.as_tensor(x, dtype=torch.float32, device=device)
    y_device = torch.as_tensor((y - y.mean()) / y.std(), dtype=torch.float32, device=device)
    start = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(y))
        loss_sum = torch.zeros((), device=device)
        for start_row in range(0, len(y), BATCH_SIZE):
            positions = order[start_row:start_row + BATCH_SIZE]
            query = torch.as_tensor(positions, device=device)
            molecules = role_concatenation(model, by_role, positions, device)
            predictions = model.predictor(torch.cat((molecules, x_device[query]), dim=1)).squeeze(1)
            loss = torch.nn.functional.mse_loss(predictions, y_device[query])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            loss_sum += loss.detach() * len(positions)
        value = loss_sum.item() / len(y)
        if not np.isfinite(value):
            raise FloatingPointError(f"Invalid loss in {phase} at epoch {epoch}")
        print(phase, "epoch", epoch, "train_MSE_scaled", round(value, 5),
              "elapsed_seconds", round(time.monotonic() - start, 1), flush=True)
        if checkpoint is not None and epoch in CHECKPOINTS:
            checkpoint(model, epoch)
    return model.eval()

def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    device = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cuda")
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    data = np.load(RUN / "inputs_and_split.npz")
    a, b, y, strata = (data[key] for key in ("a", "b", "y", "strata"))
    smiles = pd.read_csv(RUN / "canonical_smiles.csv", keep_default_na=False).to_numpy()
    shared = pd.read_pickle(RUN / "process_and_flags.pkl")
    assert len(smiles) == len(shared) == len(y) == 7302
    assert len(a) == 5841 and len(b) == 1461 and not np.intersect1d(a, b).size
    print("ENCODER", chemprop_version, torch.__version__, socket.gethostname(), device_name, flush=True)
    inner_fit, inner_validation = train_test_split(
        a, test_size=0.15, stratify=strata[a], random_state=SEED + 1,
    )
    inner_fit = np.sort(inner_fit)
    inner_validation = np.sort(inner_validation)
    assert set(np.r_[inner_fit, inner_validation]) == set(a)
    assert not np.intersect1d(inner_fit, inner_validation).size
    inner_x, val_x = fit_context(shared, inner_fit, inner_validation)
    checks = []

    def validate(model, epoch):
        learned = structure_vectors(model, smiles[np.r_[inner_fit, inner_validation]], device)
        v = len(inner_fit)
        predictions, _, varying = fit_extra(
            inner_x, learned[:v], y[inner_fit], val_x, learned[v:],
        )
        result = {"epoch": epoch, **scores(y[inner_validation], predictions),
                  "varying_embedding_dimensions": int(varying.sum())}
        checks.append(result)
        write_json("encoder_validation.json", checks)
        print("INNER_VALIDATION", json.dumps(result), flush=True)

    train_encoder(smiles[inner_fit], inner_x, y[inner_fit], max(CHECKPOINTS), device,
                  phase="INNER", checkpoint=validate)
    best = max(checks, key=lambda s: (s["pearson_r"], -s["mae_pce_pp"], -s["epoch"]))
    print("LOCKED_EPOCH", best["epoch"], flush=True)
    fit_x, test_x = (data[key] for key in ("process_train", "process_test"))
    final = train_encoder(smiles[a], fit_x, y[a], best["epoch"], device, phase="FINAL")
    learned = structure_vectors(final, smiles[np.r_[a, b]], device)
    # Verify that the exported two-role embedding equals Chemprop's pre-descriptor fingerprint.
    with torch.inference_mode():
        reference = final.fingerprint([molecular_batch(smiles[a[:16], k], device) for k in range(2)])
        np.testing.assert_allclose(learned[:16], reference.cpu().numpy(), rtol=2e-4, atol=2e-5)
    predictions, estimator, varying = fit_extra(
        fit_x, learned[:len(a)], y[a], test_x, learned[len(a):],
    )
    # Only score the held-out labels after the full fit and prediction.
    baseline = np.load(RUN / "morgan_predictions.npy")
    frozen_scores = json.loads((RUN / "morgan_scores.json").read_text())
    reference_score = scores(y[b], baseline)
    assert {k: frozen_scores[k] for k in reference_score} == reference_score
    chemprop_score = scores(y[b], predictions)
    comparison = {
        "Morgan+ExtraTrees": reference_score, "Chemprop+ExtraTrees": chemprop_score,
        "chemprop_minus_morgan": {
            k: chemprop_score[k] - reference_score[k] for k in ("pearson_r", "mae_pce_pp")
        },
    }
    sample = pd.read_csv(RUN / "split_assignments.csv").iloc[b].reset_index(drop=True)
    assert sample["set"].eq("test").all()
    sample[base.LABEL] = y[b]
    sample["Morgan_ExtraTrees"] = baseline
    sample["Chemprop_ExtraTrees"] = predictions
    sample.to_csv(RUN / "test_predictions.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(RUN / "chemprop_embeddings.npz",
        train=learned[:len(a)], test=learned[len(a):],
        train_sample_id=pd.read_csv(RUN / "split_assignments.csv").sample_id.to_numpy()[a],
        test_sample_id=sample.sample_id.to_numpy(),
        embedding_columns_used=varying)
    torch.save({
        "state_dict": final.cpu().state_dict(),
        "compound_vector_dimensions": HIDDEN_SIZE,
        "depth": DEPTH,
        "network_context_dimensions": fit_x.shape[1],
        "target_mean": float(y[a].mean()),
        "target_scale": float(y[a].std()),
    }, RUN / "chemprop_model.pt")
    transformer = __import__("strict_models").preprocess(shared.columns).fit(shared.iloc[a])
    joblib.dump({"model": estimator, "context_transformer": transformer,
                 "embedding_columns_used": varying}, RUN / "chemprop_extra_trees.joblib", compress=3)
    write_json("chemprop_metadata.json", {
        "host": socket.gethostname(), "device": device_name, "torch": torch.__version__,
        "chemprop": chemprop_version, "pretrained_weights": False, "vector_dimensions_per_role": HIDDEN_SIZE,
        "depth": DEPTH, "aggregation": "mean", "train_n": len(a), "test_n": len(b),
        "inner_train_n": len(inner_fit), "inner_validation_n": len(inner_validation),
        "selected_epoch": best["epoch"], "outer_stratified_seed": SEED,
        "fingerprint_scope": "Donor and acceptor embeddings before device descriptors",
        "varying_embedding_dimensions": int(varying.sum()), "batch_size": BATCH_SIZE,
    })
    write_json("scores.json", comparison)
    print("COMPLETE", json.dumps(comparison), flush=True)

if __name__ == "__main__":
    main()
