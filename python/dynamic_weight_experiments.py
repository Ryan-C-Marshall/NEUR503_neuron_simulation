import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from neuron_simulation_utils import Neuron


REFERENCE_SYNAPSE_COUNT = 50
LTP_WEIGHT_DETERMINED_DECAY_CONSTANT = 2.0
C_PROPORTION = 0.30
BASE_RATIO = 0.2
BASE_RATE_PER_MS = 7.0
EXCITATORY_DECAY_TAU_MS = 5.0
INITIAL_MEAN_DRIVE = 0.25
WEIGHT_BUDGET = INITIAL_MEAN_DRIVE / (
    (BASE_RATE_PER_MS / 1000.0) * EXCITATORY_DECAY_TAU_MS
)


def make_dynamic_postsynaptic_rule(neuron, k0=2.0, k_alpha=1.0):
    synapse_ratio = REFERENCE_SYNAPSE_COUNT / neuron.synapse_count
    k = k0 * (neuron.synapse_count / REFERENCE_SYNAPSE_COUNT) ** k_alpha
    prefactor = k0 * synapse_ratio

    def rule(postsynaptic_spike_flag):
        if not postsynaptic_spike_flag:
            return np.zeros(neuron.synapse_count)
        return (
            neuron.ltp_step_size
            * neuron.presynaptic_trace
            * np.exp(-k * neuron.synaptic_weights)
            * prefactor
        )

    return rule


def make_neuron(
    N,
    *,
    seed,
    ltd_ratio=BASE_RATIO,
    shared_noise_ratio=0.5,
    k0=LTP_WEIGHT_DETERMINED_DECAY_CONSTANT,
    k_alpha=1.0,
    ltp_step_size=0.0015 * 15,
    freeze_weights=False,
):
    np.random.seed(seed)
    proportion_c = C_PROPORTION
    n_c = int(round(N * proportion_c))
    neuron = Neuron(
        input_count=N,
        ltp_trace_tau=20.0,
        ltd_trace_tau=20.0,
        ltp_step_size=ltp_step_size,
        ltd_step_size_ratio=ltd_ratio,
        weight_ceiling=1,
        excitatory_decay_tau=EXCITATORY_DECAY_TAU_MS,
        resting_voltage=-74.0,
        reset_voltage=-80.0,
        excitatory_reversal_voltage=0.0,
        membrane_tau=10.0,
        spike_threshold=-55.0,
        noise_multiplier=0.3 * np.sqrt(2),
        synaptic_weight_decay_tau=3_000_000.0,
        target_firing_rate_hz=None if freeze_weights else 7.0,
        initial_mean_drive=INITIAL_MEAN_DRIVE,
        homeostatic_plasticity_step_size=None if freeze_weights else 1e-7,
        homeostatic_plasticity_firing_rate_integration_tau=5000,
    )
    neuron.set_weight_delta_rules(
        postsynaptic_weight_delta_rule=make_dynamic_postsynaptic_rule(
            neuron, k0=k0, k_alpha=k_alpha
        )
    )
    neuron.configure_inputs(
        base_presynaptic_cortical_firing_rate_per_ms=BASE_RATE_PER_MS,
        shared_noise_ratio=shared_noise_ratio,
        input_group_labels=[1] * n_c + [2] * (N - n_c),
        average_correlation_time_ms=20.0,
        group_correlation_flags=[True, False],
        time_step_ms=1.0,
    )
    return neuron


def group_masks(neuron):
    labels = neuron.input_group_labels
    return labels == 1, labels == 2


def write_csv(path, fieldnames, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_instrumented_from_csv(output_dir, N):
    csv_path = output_dir / f"instrumented_N{N}_time.csv"
    if not csv_path.exists():
        return
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    times_s = np.array([float(row["time_ms"]) for row in rows]) / 1000.0

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    axes[0, 0].plot(times_s, [float(row["sum_w"]) for row in rows])
    axes[0, 0].set(title=r"$\Sigma w$", xlabel="Time (s)", ylabel="Sum of weights")
    axes[0, 1].plot(times_s, [float(row["firing_rate_hz"]) for row in rows])
    axes[0, 1].set(title="Firing rate", xlabel="Time (s)", ylabel="Hz")
    axes[1, 0].plot(times_s, [float(row["ltd_step_size_ratio"]) for row in rows])
    axes[1, 0].set(title="ltd_step_size_ratio", xlabel="Time (s)")
    axes[1, 1].plot(times_s, [float(row["mean_w_C"]) for row in rows], label="C")
    axes[1, 1].plot(times_s, [float(row["mean_w_U"]) for row in rows], label="U")
    axes[1, 1].set(title="Mean group weights", xlabel="Time (s)", ylabel="Weight")
    axes[1, 1].legend()
    fig.savefig(output_dir / f"instrumented_N{N}_timeseries.png", dpi=150)
    plt.close(fig)


def plot_instrumented_histograms(output_dir, N):
    npz_path = output_dir / f"instrumented_N{N}_histogram.npz"
    if not npz_path.exists():
        return
    data = np.load(npz_path)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(data["C"], bins=20, alpha=0.65, label="C")
    ax.hist(data["U"], bins=20, alpha=0.65, label="U")
    ax.set(
        title=f"Normalized weight histogram, N={N}",
        xlabel="w * N / 50",
        ylabel="Synapse count",
    )
    ax.legend()
    fig.savefig(output_dir / f"instrumented_N{N}_histogram.png", dpi=150)
    plt.close(fig)


def plot_ablation_from_csv(output_dir, N, variant):
    csv_path = output_dir / f"ablation_N{N}_{variant}_time.csv"
    if not csv_path.exists():
        return
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    times_s = np.array([float(row["time_ms"]) for row in rows]) / 1000.0

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
    axes[0].plot(times_s, [float(row["mean_w_C"]) for row in rows], label="C")
    axes[0].plot(times_s, [float(row["mean_w_U"]) for row in rows], label="U")
    axes[0].set(title=f"N={N}, {variant}: mean group weights", xlabel="Time (s)", ylabel="Weight")
    axes[0].legend()
    axes[1].plot(times_s, [float(row["firing_rate_hz"]) for row in rows])
    axes[1].set(title="Firing rate", xlabel="Time (s)", ylabel="Hz")
    fig.savefig(output_dir / f"ablation_N{N}_{variant}.png", dpi=150)
    plt.close(fig)


def plot_force_field(output_dir, N):
    csv_path = output_dir / f"force_field_N{N}.csv"
    if not csv_path.exists():
        return
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return

    ratios = sorted(set(float(row["ltd_step_size_ratio"]) for row in rows))
    for field in ("net_drift_C", "net_drift_U", "R_N"):
        fig, axes = plt.subplots(
            1, len(ratio_values := ratios),
            figsize=(5 * len(ratio_values), 4),
            constrained_layout=True,
            squeeze=False,
        )
        for axis, ratio in zip(axes[0], ratio_values):
            slice_rows = [row for row in rows if float(row["ltd_step_size_ratio"]) == ratio]
            w_c = np.array([float(row["w_C"]) for row in slice_rows])
            w_u = np.array([float(row["w_U"]) for row in slice_rows])
            values = np.array([float(row[field]) for row in slice_rows])

            unique_c = np.unique(w_c)
            unique_u = np.unique(w_u)
            grid = np.full((len(unique_c), len(unique_u)), np.nan)
            for wc, wu, value in zip(w_c, w_u, values):
                grid[np.where(unique_c == wc)[0][0], np.where(unique_u == wu)[0][0]] = value

            extent = [unique_u.min(), unique_u.max(), unique_c.min(), unique_c.max()]
            image = axis.imshow(
                grid,
                origin="lower",
                aspect="auto",
                extent=extent,
                cmap="RdBu_r",
            )
            fig.colorbar(image, ax=axis, label=field)
            fixed_w_c = float(slice_rows[0]["fixed_point_w_C"])
            axis.axvline(0.0, color="black", linestyle="--", linewidth=0.8)
            axis.axhline(fixed_w_c, color="black", linestyle="--", linewidth=0.8)
            axis.scatter([0.0], [fixed_w_c], color="lime", edgecolor="black", s=50, label="fixed point")
            axis.set(
                title=f"{field}, ratio={ratio:g}",
                xlabel=r"$w_U$",
                ylabel=r"$w_C$",
            )
            axis.legend(loc="upper right")

        fig.suptitle(f"Force field: N={N}")
        fig.savefig(output_dir / f"force_field_N{N}_{field}.png", dpi=150)
        plt.close(fig)


def run_instrumented(N, duration_ms, sample_interval_ms, seed, output_dir, plot=True):
    neuron = make_neuron(N, seed=seed)
    c_mask, u_mask = group_masks(neuron)
    initial_weights = neuron.synaptic_weights.copy()
    time_trace = []
    spike_count = 0
    window_spikes = 0
    last_sample_ms = 0

    while neuron.elapsed_time_ms < duration_ms:
        result = neuron.tick(copy_results=False, include_postsynaptic_history=False)
        window_spikes += int(result["postsynaptic_spike"])
        spike_count += int(result["postsynaptic_spike"])

        elapsed = int(neuron.elapsed_time_ms)
        if elapsed - last_sample_ms >= sample_interval_ms:
            rate_hz = 1000.0 * window_spikes / (elapsed - last_sample_ms)
            weights = neuron.synaptic_weights
            time_trace.append(
                {
                    "time_ms": elapsed,
                    "sum_w": float(weights.sum()),
                    "firing_rate_hz": float(rate_hz),
                    "ltd_step_size_ratio": float(neuron.ltd_step_size_ratio),
                    "mean_w_C": float(weights[c_mask].mean()),
                    "mean_w_U": float(weights[u_mask].mean()),
                    "normalized_sum_w_N50": float(weights.sum() * N / REFERENCE_SYNAPSE_COUNT),
                }
            )
            window_spikes = 0
            last_sample_ms = elapsed

    weights = neuron.synaptic_weights
    firing_rate_hz = 1000.0 * spike_count / duration_ms
    summary = {
        "experiment": "instrumented",
        "N": N,
        "duration_s": duration_ms / 1000.0,
        "seed": seed,
        "initial_sum_w": float(initial_weights.sum()),
        "final_sum_w": float(weights.sum()),
        "mean_firing_rate_hz": firing_rate_hz,
        "final_ltd_step_size_ratio": float(neuron.ltd_step_size_ratio),
        "initial_mean_w_C": float(initial_weights[c_mask].mean()),
        "initial_mean_w_U": float(initial_weights[u_mask].mean()),
        "final_mean_w_C": float(weights[c_mask].mean()),
        "final_mean_w_U": float(weights[u_mask].mean()),
        "final_mean_w_C_normalized": float(weights[c_mask].mean() * N / REFERENCE_SYNAPSE_COUNT),
        "final_mean_w_U_normalized": float(weights[u_mask].mean() * N / REFERENCE_SYNAPSE_COUNT),
    }

    csv_path = output_dir / f"instrumented_N{N}_time.csv"
    write_csv(csv_path, list(time_trace[0]), time_trace)

    normalized = weights * N / REFERENCE_SYNAPSE_COUNT
    np.savez(
        output_dir / f"instrumented_N{N}_histogram.npz",
        normalized_weights=normalized,
        C=normalized[c_mask],
        U=normalized[u_mask],
    )
    if plot:
        plot_instrumented_from_csv(output_dir, N)
        plot_instrumented_histograms(output_dir, N)

    return summary


def scan_force_field(N, duration_ms, seed, output_dir, w_values=None, ratio_values=None, plot=True):
    n_c = int(round(N * C_PROPORTION))
    fixed_w_c = WEIGHT_BUDGET / n_c
    if w_values is None:
        w_values = sorted(set([fixed_w_c * 0.75, fixed_w_c, fixed_w_c * 1.25]))
    if ratio_values is None:
        ratio_values = [0.1, 0.2, 0.4]
    w_u_values = sorted(set([0.0, fixed_w_c * 0.25, fixed_w_c * 0.5]))

    rows = []
    run_index = 0
    for w_c in w_values:
        for w_u in w_u_values:
            for ratio in ratio_values:
                run_index += 1
                neuron = make_neuron(
                    N,
                    seed=seed + run_index,
                    ltd_ratio=ratio,
                    freeze_weights=True,
                    ltp_step_size=1e-10,
                )
                c_mask, u_mask = group_masks(neuron)
                neuron.synaptic_weights[c_mask] = w_c
                neuron.synaptic_weights[u_mask] = w_u

                post_c = post_u = pre_c = pre_u = 0.0
                spike_count = 0
                for _ in range(duration_ms):
                    result = neuron.tick(copy_results=False, include_postsynaptic_history=False)
                    spike_count += int(result["postsynaptic_spike"])
                    post_delta = result["postsynaptic_weight_delta"]
                    pre_delta = result["presynaptic_weight_delta"]
                    post_c += post_delta[c_mask].mean() / neuron.ltp_step_size
                    post_u += post_delta[u_mask].mean() / neuron.ltp_step_size
                    pre_c += pre_delta[c_mask].mean() / neuron.ltd_step_size()
                    pre_u += pre_delta[u_mask].mean() / neuron.ltd_step_size()

                post_c /= duration_ms
                post_u /= duration_ms
                pre_c /= duration_ms
                pre_u /= duration_ms
                net_c = post_c + pre_c
                net_u = post_u + pre_u
                rows.append(
                    {
                        "N": N,
                        "N_C": n_c,
                        "w_C": w_c,
                        "w_U": w_u,
                        "ltd_step_size_ratio": ratio,
                        "post_drift_C": post_c,
                        "post_drift_U": post_u,
                        "pre_drift_C": pre_c,
                        "pre_drift_U": pre_u,
                        "net_drift_C": net_c,
                        "net_drift_U": net_u,
                        "R_N": net_c - net_u,
                        "firing_rate_hz": 1000.0 * spike_count / duration_ms,
                        "fixed_point_w_C": fixed_w_c,
                        "fixed_point_distance_w_C": w_c - fixed_w_c,
                        "fixed_point_distance_w_U": w_u,
                    }
                )

    csv_path = output_dir / f"force_field_N{N}.csv"
    write_csv(csv_path, list(rows[0]), rows)
    if plot:
        plot_force_field(output_dir, N)
    return rows


def run_ablation(N, duration_ms, seed, output_dir, variant, plot=True, **variant_kwargs):
    neuron = make_neuron(N, seed=seed, **variant_kwargs)
    c_mask, u_mask = group_masks(neuron)
    time_rows = []
    window_spikes = 0
    last_sample_ms = 0
    spike_count = 0
    while neuron.elapsed_time_ms < duration_ms:
        result = neuron.tick(copy_results=False, include_postsynaptic_history=False)
        window_spikes += int(result["postsynaptic_spike"])
        spike_count += int(result["postsynaptic_spike"])
        elapsed = int(neuron.elapsed_time_ms)
        if elapsed - last_sample_ms >= 1000:
            weights = neuron.synaptic_weights
            time_rows.append(
                {
                    "time_ms": elapsed,
                    "sum_w": float(weights.sum()),
                    "firing_rate_hz": 1000.0 * window_spikes / (elapsed - last_sample_ms),
                    "ltd_step_size_ratio": float(neuron.ltd_step_size_ratio),
                    "mean_w_C": float(weights[c_mask].mean()),
                    "mean_w_U": float(weights[u_mask].mean()),
                }
            )
            window_spikes = 0
            last_sample_ms = elapsed

    weights = neuron.synaptic_weights
    summary = {
        "experiment": "ablation",
        "variant": variant,
        "N": N,
        "duration_s": duration_ms / 1000.0,
        "seed": seed,
        "final_sum_w": float(weights.sum()),
        "mean_firing_rate_hz": 1000.0 * spike_count / duration_ms,
        "final_ltd_step_size_ratio": float(neuron.ltd_step_size_ratio),
        "final_mean_w_C": float(weights[c_mask].mean()),
        "final_mean_w_U": float(weights[u_mask].mean()),
        "final_weight_gap_C_minus_U": float(weights[c_mask].mean() - weights[u_mask].mean()),
        "winner_count_C": int(np.sum(weights[c_mask] > np.median(weights))),
        "winner_count_U": int(np.sum(weights[u_mask] > np.median(weights))),
        "loser_count_C": int(np.sum(weights[c_mask] <= np.median(weights))),
        "loser_count_U": int(np.sum(weights[u_mask] <= np.median(weights))),
    }

    csv_path = output_dir / f"ablation_N{N}_{variant}_time.csv"
    write_csv(csv_path, list(time_rows[0]), time_rows)
    if plot:
        plot_ablation_from_csv(output_dir, N, variant)
    return summary


def write_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def plot_from_directory(output_dir):
    output_dir = output_dir.resolve()
    if not output_dir.is_dir():
        raise ValueError(f"Plot input directory does not exist: {output_dir}")

    for csv_path in sorted(output_dir.glob("instrumented_N*_time.csv")):
        N = int(csv_path.stem.split("_N")[1].split("_")[0])
        plot_instrumented_from_csv(output_dir, N)
        plot_instrumented_histograms(output_dir, N)

    for csv_path in sorted(output_dir.glob("ablation_N*_time.csv")):
        parts = csv_path.stem.split("_")
        N = int(parts[1].removeprefix("N"))
        variant = "_".join(parts[2:-1]) if parts[-1] == "time" else "_".join(parts[2:])
        plot_ablation_from_csv(output_dir, N, variant)

    for csv_path in sorted(output_dir.glob("force_field_N*.csv")):
        N = int(csv_path.stem.removeprefix("force_field_N"))
        plot_force_field(output_dir, N)

    print(f"Regenerated plots from {output_dir}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--instrument-duration-ms", type=int, default=2_000_000)
    parser.add_argument("--force-duration-ms", type=int, default=200_000)
    parser.add_argument("--ablation-duration-ms", type=int, default=2_000_000)
    parser.add_argument("--sample-interval-ms", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=503)
    parser.add_argument("--output-dir", type=Path, default=Path("experiment_outputs"))
    parser.add_argument(
        "--plot-from",
        type=Path,
        default=None,
        help="Only regenerate plots from an existing experiment output directory.",
    )
    plot_group = parser.add_mutually_exclusive_group()
    plot_group.add_argument(
        "--plot",
        dest="plot",
        action="store_true",
        help="Generate plots during the experiment run (default).",
    )
    plot_group.add_argument(
        "--no-plot",
        dest="plot",
        action="store_false",
        help="Do not generate plots during the experiment run.",
    )
    parser.set_defaults(plot=True)
    parser.add_argument("--quick", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.plot_from is not None:
        plot_from_directory(args.plot_from)
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.quick:
        args.instrument_duration_ms = 100_000
        args.force_duration_ms = 20_000
        args.ablation_duration_ms = 100_000

    summaries = []

    for N in (50, 100, 200):
        summaries.append(
            run_instrumented(
                N,
                args.instrument_duration_ms,
                args.sample_interval_ms,
                args.seed + N,
                args.output_dir,
                plot=args.plot,
            )
        )

    force_rows = []
    for N in (50, 100, 200):
        force_rows.extend(
            scan_force_field(
                N,
                args.force_duration_ms,
                args.seed + 1000 + N,
                args.output_dir,
                plot=args.plot,
            )
        )

    ablation_summaries = []
    for N in (50, 100):
        ablation_summaries.append(
            run_ablation(
                N,
                args.ablation_duration_ms,
                args.seed + 2000 + N,
                args.output_dir,
                "baseline",
                plot=args.plot,
            )
        )
        ablation_summaries.append(
            run_ablation(
                N,
                args.ablation_duration_ms,
                args.seed + 3000 + N,
                args.output_dir,
                "ltd_50_over_N",
                plot=args.plot,
                ltd_ratio=BASE_RATIO * REFERENCE_SYNAPSE_COUNT / N,
            )
        )
        ablation_summaries.append(
            run_ablation(
                N,
                args.ablation_duration_ms,
                args.seed + 4000 + N,
                args.output_dir,
                "shared_noise_zero",
                plot=args.plot,
                shared_noise_ratio=0.0,
            )
        )
        ablation_summaries.append(
            run_ablation(
                N,
                args.ablation_duration_ms,
                args.seed + 5000 + N,
                args.output_dir,
                "k_alpha_0p5",
                plot=args.plot,
                k_alpha=0.5,
            )
        )

    summaries.extend(force_rows)
    summaries.extend(ablation_summaries)
    write_json(
        args.output_dir / "metrics.json",
        {
            "model_terms": {
                "reference_N": REFERENCE_SYNAPSE_COUNT,
                "C_proportion": C_PROPORTION,
                "base_ltd_step_size_ratio": BASE_RATIO,
                "k0": LTP_WEIGHT_DETERMINED_DECAY_CONSTANT,
                "initial_mean_drive": INITIAL_MEAN_DRIVE,
                "implied_weight_budget": WEIGHT_BUDGET,
                "normalization": "w * N / 50",
            },
            "metrics": summaries,
        },
    )
    print(f"Wrote experiment outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
