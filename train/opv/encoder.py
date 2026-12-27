"""Two independent message-passing networks trained on the 5,841 training rows."""
from functools import lru_cache
import time

import numpy as np
from chemprop import featurizers, models, nn
from chemprop.data.collate import BatchMolGraph
from rdkit import Chem
import torch

from .data import SEED

HIDDEN_SIZE = 128
DEPTH = 3
EPOCHS = 40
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
    if result.shape != (len(smiles), 2 * HIDDEN_SIZE) or not np.isfinite(result).all():
        raise ValueError("Invalid Chemprop embeddings")
    return result


def train_encoder(smiles, x, y, device):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = make_model(x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    batches = (len(y) + BATCH_SIZE - 1) // BATCH_SIZE
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS * batches, eta_min=0.00012,
    )
    by_role = grouped_inputs(smiles)
    for structures, _ in by_role:
        for s in structures:
            graph(s)
    x_device = torch.as_tensor(x, dtype=torch.float32, device=device)
    y_device = torch.as_tensor((y - y.mean()) / y.std(), dtype=torch.float32, device=device)
    start = time.monotonic()
    for epoch in range(1, EPOCHS + 1):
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
            raise FloatingPointError(f"Invalid loss at epoch {epoch}")
        if epoch == 1 or epoch % 10 == 0:
            print(f"epoch {epoch}/{EPOCHS} | train MSE (scaled) {value:.5f} | "
                  f"{time.monotonic() - start:.1f}s", flush=True)
    return model.eval()


def embeddings(smiles, fit_x, split, device_name):
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Install CUDA-enabled PyTorch or specify --device cpu.")
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    torch.use_deterministic_algorithms(True)
    device = torch.device(device_name)
    net = train_encoder(smiles[split.train], fit_x, split.y_train, device)
    ordered = smiles[np.r_[split.train, split.test]]
    vectors = structure_vectors(net, ordered, device)
    train, test = np.split(vectors, [len(split.train)])
    keep = np.ptp(train, axis=0) != 0
    return train[:, keep], test[:, keep]
