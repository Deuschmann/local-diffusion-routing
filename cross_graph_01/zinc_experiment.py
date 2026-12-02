"""Use the official ZINC subset with exact-duplicate validation isolation."""

import json
from pathlib import Path

import experiment


class ZincFeatureSchema(experiment.ZINC):
    num_atom_types = 28
    num_bond_types = 4

    def download(self):
        if self.force_reload or not all(Path(path).is_file() for path in self.processed_paths):
            super().download()


def setup(dataset):
    if dataset != "zinc":
        raise ValueError("Use experiment.py for D&D")
    train, official_val = (experiment.load_graphs(dataset, part) for part in ("train", "val"))
    if (len(train), len(official_val)) != (10000, 1000):
        raise RuntimeError("Unexpected official ZINC split sizes")
    train_keys = {experiment.graph_signature(graph) for graph in train}
    val = [graph for graph in official_val if experiment.graph_signature(graph) not in train_keys]
    # The filtered validation partition has its own protocol name before the
    # shared runner adds the appropriate regression objective and metric.
    protocol = experiment.settings("zinc_exact_disjoint_val", train, val)
    protocol.update(dataset=dataset, checkpoint_metric="mae",
                    official_val_graphs=len(official_val),
                    exact_train_duplicates_removed_from_val=len(official_val) - len(val))
    protocol["code_sha256"][Path(__file__).name] = experiment.sha256(Path(__file__))
    return train, val, json.loads(json.dumps(protocol))


if __name__ == "__main__":
    experiment.ZINC = ZincFeatureSchema
    experiment.setup = setup
    experiment.main()
