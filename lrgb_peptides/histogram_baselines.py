"""Official LRGB splits with graph-level histograms and no message passing."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import sklearn
import torch
from sklearn.metrics import average_precision_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler


TASKS = ("peptidesfunc", "peptidesstruct")
SPLITS = {"train": 10873, "val": 2331, "test": 2331}
FEATURES = ("atom_type", "all_atoms_bonds")


def load(archive, task, split):
    with ZipFile(archive) as contents:
        with contents.open(f"{task}/{split}.pt") as source:
            graphs = torch.load(source, map_location="cpu", weights_only=True)
    if len(graphs) != SPLITS[split]:
        raise ValueError(f"Unexpected official split size for {task}/{split}")
    return graphs


def learn_vocab(graphs):
    vocab = (list(set() for _ in range(9)), list(set() for _ in range(3)))
    for nodes, bonds, _, _ in graphs:
        for tensors, entries in ((nodes, vocab[0]), (bonds, vocab[1])):
            minima, maxima = tensors.aminmax(dim=0)
            for seen, low, high in zip(entries, minima.tolist(), maxima.tolist()):
                if low < 0 or high > 1024:
                    raise RuntimeError("Unexpected categorical feature encoding")
                seen.add(high)
    return [tuple(max(c) + 1 for c in group) for group in vocab]


def histogram(a, widths):
    a = a.numpy()
    result = []
    for values, known_width in zip(a.T, widths):
        # The final bin collects categories outside the training range.
        counts = np.bincount(np.minimum(values, known_width), minlength=known_width+1)
        result.append(counts / max(len(values), 1))
    return result


def describe(graphs, vocab, label_width):
    feat = {name: [] for name in FEATURES}
    targets, node_count, edge_count, fingerprints = [], [], [], []
    for nodes, bonds, edges, y in graphs:
        if (nodes.ndim != 2 or nodes.size(1) != 9 or bonds.shape != (edges.size(1), 3)
                or edges.shape[0] != 2 or y.shape != (1, label_width)):
            raise ValueError("Unexpected LRGB graph tensor shape")
        if edges.numel() and (int(edges.min()) < 0 or int(edges.max()) >= len(nodes)):
            raise ValueError("Edge index outside its graph")
        atom = histogram(nodes, vocab[0])
        bond = histogram(bonds, vocab[1])
        feat["atom_type"].append(atom[0])
        feat["all_atoms_bonds"].append(np.concatenate(
            [np.log1p([len(nodes), len(bonds)])] + atom + bond))
        targets.append(y.numpy().reshape(-1))
        node_count.append(len(nodes))
        edge_count.append(len(bonds))
        signature = hashlib.blake2b(digest_size=16)
        for tensor in (nodes, edges, bonds):
            signature.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
            signature.update(tensor.contiguous().numpy().tobytes())
        fingerprints.append(signature.hexdigest())
    n = np.array(node_count)
    e = np.array(edge_count)
    return {k: np.stack(v) for k, v in feat.items()}, np.stack(targets), {
        "graphs": len(n), "mean_nodes": float(np.mean(n)), "max_nodes": int(n.max()),
        "mean_directed_edges": float(np.mean(e)), "nodes_total": int(n.sum()),
        "directed_edges_total": int(e.sum()), "graphs_with_512_or_more_nodes": int((n >= 512).sum()),
    }, fingerprints


def fit(task, x, y, reg):
    x = torch.as_tensor(x, dtype=torch.float64)
    y = torch.as_tensor(y, dtype=torch.float64)
    if task == "peptidesfunc":
        w = x.new_zeros((x.size(1), y.size(1)), requires_grad=True)
        b = x.new_zeros(y.size(1), requires_grad=True)
        opt = torch.optim.LBFGS((w, b), max_iter=180, tolerance_grad=1e-9,
                                tolerance_change=1e-12, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ w + b, y)
            loss = loss + w.square().sum()/(2*reg*y.numel())
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite logistic training objective")
            loss.backward()
            return loss

        opt.step(closure)
        return w.detach(), b.detach()
    mx, my = x.mean(0), y.mean(0)
    centered = x - mx
    w = torch.linalg.solve(centered.T @ centered + reg*torch.eye(x.size(1), dtype=x.dtype),
                           centered.T @ (y-my))
    return w, my - mx @ w


def predict(model, x):
    w, b = model
    return (torch.as_tensor(x, dtype=w.dtype) @ w + b).numpy()


def metric(task, y, pred):
    if not np.isfinite(pred).all():
        raise ValueError("Non-finite prediction")
    if task == "peptidesfunc":
        if not np.isin(y, (0, 1)).all() or not all(len(np.unique(col)) == 2 for col in y.T):
            raise ValueError("Unexpected multilabel targets")
        return float(average_precision_score(y, pred, average="macro"))
    return float(mean_absolute_error(y, pred))


def atomic_save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def run_task(task, archive, output):
    dim = 10 if task == "peptidesfunc" else 11
    train = load(archive, task, "train")
    vocab = learn_vocab(train)
    x_train, y_train, train_stats, train_ids = describe(train, vocab, dim)
    del train
    val = load(archive, task, "val")
    x_val, y_val, val_stats, val_ids = describe(val, vocab, dim)
    del val
    report = {"task": task, "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
              "torch": str(torch.__version__), "sklearn": sklearn.__version__,
              "solver": "torch float64 LBFGS or ridge normal equations",
              "metric": "macro_AP" if task == "peptidesfunc" else "MAE", "runs": [],
              "splits": {"train": train_stats, "val": val_stats}}
    selected = []
    for feature_name in FEATURES:
        scaler = StandardScaler().fit(x_train[feature_name])
        x = scaler.transform(x_train[feature_name])
        validation = scaler.transform(x_val[feature_name])
        candidates = (0.01, 0.1, 1.0, 10.0) if task == "peptidesfunc" else (0.1, 1., 10., 100.)
        choices = []
        for regularization in candidates:
            models = fit(task, x, y_train, regularization)
            val_metric = metric(task, y_val, predict(models, validation))
            choices.append((val_metric, regularization, models))
        select = max if task == "peptidesfunc" else min
        val_metric, regularization, chosen = select(choices, key=lambda row: row[0])
        row = {"features": feature_name, "dimension": x.shape[1], "validation": val_metric,
               "trainable_parameters": (x.shape[1]+1)*dim,
               "locked_regularization": regularization,
               "validation_grid": [{"value": c, "metric": m} for m, c, _ in choices]}
        report["runs"].append(row)
        selected.append((scaler, chosen))
    atomic_save(output/f"{task}_validation.json", report)
    test = load(archive, task, "test")
    x_test, y_test, test_stats, test_ids = describe(test, vocab, dim)
    del test
    report["splits"]["test"] = test_stats
    report["exact_ordered_graph_overlap"] = {
        "train_val": len(set(train_ids) & set(val_ids)),
        "train_test": len(set(train_ids) & set(test_ids)),
        "val_test": len(set(val_ids) & set(test_ids)),
    }
    seen = set(train_ids) | set(val_ids)
    unseen = np.array([entry not in seen for entry in test_ids], dtype=bool)
    report["test_graphs_without_exact_train_or_val_match"] = int(unseen.sum())
    for row, (scaler, models) in zip(report["runs"], selected):
        predictions = predict(models, scaler.transform(x_test[row["features"]]))
        row["test"] = metric(task, y_test, predictions)
        row["test_without_exact_train_or_val_match"] = metric(task, y_test[unseen], predictions[unseen])
        print(task, row["features"], report["metric"], f'{row["test"]:.5f}', flush=True)
    atomic_save(output/f"{task}_histograms.json", report)
    return train_ids, val_ids, test_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    structures = [run_task(task, args.data/f"{task}.zip", args.output) for task in TASKS]
    atomic_save(args.output/"official_split_audit.json", {
        "graph_order_matches_between_tasks": dict(zip(SPLITS, [a == b for a, b in zip(*structures)])),
        "split_sizes": SPLITS,
    })


if __name__ == "__main__":
    main()
