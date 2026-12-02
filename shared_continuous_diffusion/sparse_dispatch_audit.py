"""Audit exact zero-activity skipping of the shared diffusion reaction."""

import argparse
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch

from diffusion import SharedDiffusion


class SparseReaction(SharedDiffusion):
    """Run the same reaction only where a carrier has positive mass."""

    def update_at(self, state, mass):
        flat = state.flatten(0, 1)
        active_indices = mass.flatten().nonzero().squeeze(1)
        active_state = flat.index_select(0, active_indices)
        updated = self.update(active_state)
        return torch.zeros_like(flat).index_copy(0, active_indices, updated).view_as(state)


def make_input(count, batch=128, seed=608):
    generator = torch.Generator().manual_seed(seed)
    anchors = torch.tensor([-1.61, 1.61])
    relay = torch.linspace(anchors[0], anchors[1], 8)[1:-1]
    empty = torch.arange(count - 8).float() * 0.46 + 5.0
    x = torch.cat((anchors, relay, empty))
    path = torch.stack((x, torch.zeros_like(x)), dim=-1)
    rotation = torch.rand(batch, 1, generator=generator) - 0.5
    cosine, sine = rotation.cos(), rotation.sin()
    horizontal, vertical = path[:, 0], path[:, 1]
    positions = torch.stack((cosine * horizontal - sine * vertical,
                             sine * horizontal + cosine * vertical), dim=-1)
    shift = torch.rand(batch, 1, 2, generator=generator) - 0.5
    return torch.randn(batch, 2, 64, generator=generator), positions + shift


def milliseconds(action):
    start = perf_counter()
    action()
    return 1e3 * (perf_counter() - start)


@torch.inference_mode()
def run_case(mode, width, count, seed):
    torch.manual_seed(seed)
    dense = SharedDiffusion(mode, width=width, steps=8).eval()
    sparse = SparseReaction(mode, width=width, steps=8).eval()
    # Nonzero drift makes the moving-coordinate comparison meaningful before any training.
    if mode == "local_flow":
        dense.velocity.weight.normal_(std=0.05)
    sparse.load_state_dict(dense.state_dict())
    x, positions = make_input(count)
    call_sizes = {"dense": [], "sparse": []}

    def record_rows(name):
        def hook(_module, args):
            state = args[0]
            call_sizes[name].append(state.numel() // state.size(-1))
        return hook

    dense_hook = dense.reaction.register_forward_pre_hook(record_rows("dense"))
    sparse_hook = sparse.reaction.register_forward_pre_hook(record_rows("sparse"))
    dense_out, dense_trace = dense(x, positions, record=True)
    sparse_out, sparse_trace = sparse(x, positions, record=True)
    dense_hook.remove()
    sparse_hook.remove()

    logit_error = (dense_out - sparse_out).abs().max().item()
    mass_error, c_error = [max((d[col] - s[col]).abs().max().item()
                              for d, s in zip(dense_trace, sparse_trace)) for col in (0, 1)]
    expected = [torch.count_nonzero(mass).item() for mass, _ in dense_trace]
    if (not torch.allclose(dense_out, sparse_out, atol=3e-6, rtol=1e-5)
            or mass_error >= 3e-6 or c_error >= 3e-6
            or call_sizes["sparse"] != expected
            or call_sizes["dense"] != [len(x) * count] * len(dense_trace)):
        raise RuntimeError(f"Dispatch mismatch: {mode}/{width}/{count}/{seed}, "
                           f"({logit_error}, {mass_error}, {c_error})")

    def dense_forward():
        return dense(x, positions)

    def sparse_forward():
        return sparse(x, positions)

    for _ in range(5):
        dense_forward()
        sparse_forward()
    samples = {"dense": [], "sparse": []}
    for trial in range(12):
        for name, operation in (("dense", dense_forward), ("sparse", sparse_forward))[::1 if trial % 2 else -1]:
            samples[name].append(milliseconds(operation))
    return {"mode": mode, "width": width, "carriers": count, "seed": seed,
            "parameters": sum(p.numel() for p in dense.parameters()),
            "dense_mlp_rows_per_sample": sum(call_sizes["dense"]) / len(x),
            "sparse_mlp_rows_per_sample": sum(call_sizes["sparse"]) / len(x),
            "max_logit_abs_difference": logit_error, "max_mass_abs_difference": mass_error,
            "max_coordinate_abs_difference": c_error,
            "dense_ms_per_batch": median(samples["dense"]), "sparse_ms_per_batch": median(samples["sparse"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    modes = ("local_distance", "local_attention", "local_flow", "global_attention")
    runs = [run_case(mode, width, carriers, seed) for mode in modes
            for width in (32, 128) for carriers in (8, 32, 64) for seed in (0, 1, 2)]
    summaries = []
    for mode in modes:
        for width in (32, 128):
            for count in (8, 32, 64):
                rows = [r for r in runs if (r["mode"], r["width"], r["carriers"]) == (mode, width, count)]
                summary = {"mode": mode, "width": width, "carriers": count, "parameters": rows[0]["parameters"]}
                for key in ("dense_mlp_rows_per_sample", "sparse_mlp_rows_per_sample",
                            "dense_ms_per_batch", "sparse_ms_per_batch"):
                    summary[key] = mean(row[key] for row in rows)
                for key in ("max_logit_abs_difference", "max_mass_abs_difference", "max_coordinate_abs_difference"):
                    summary[key] = max(row[key] for row in rows)
                summaries.append(summary)
                print(f"{mode}/{width}/{count}: rows {summary['sparse_mlp_rows_per_sample']:.2f}"
                      f" / {summary['dense_mlp_rows_per_sample']:.0f}, max logit "
                      f"{summary['max_logit_abs_difference']:.2g}, dense/sparse "
                      f"{summary['dense_ms_per_batch']:.2f}/{summary['sparse_ms_per_batch']:.2f} ms", flush=True)
    args.output.write_text(json.dumps({"settings": {"batch": 128, "steps": 8, "threads": 2,
                                                    "seeds": [0, 1, 2], "torch": str(torch.__version__)},
                                       "runs": runs, "summary": summaries}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
