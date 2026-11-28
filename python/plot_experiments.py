import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from plotting_statistics_utils import compute_normalized_cross_correlation

data_path = Path(__file__).resolve().parent / "experiment_outputs" / "experiment_run.npz"
with np.load(data_path, allow_pickle=False) as simulation_data:
    run_metadata = json.loads(str(simulation_data["metadata"]))
    voltage_time_ms = simulation_data["voltage_time_ms"].copy()
    membrane_voltage_trace = simulation_data["membrane_voltage_trace"].copy()
    correlated_group_noise_trace = simulation_data["correlated_group_noise_trace"].copy()
    postsynaptic_spike_times_ms = simulation_data["postsynaptic_spike_times_ms"].copy()
    presynaptic_event_times_ms = simulation_data["presynaptic_event_times_ms"].copy()
    presynaptic_event_total_weights = simulation_data["presynaptic_event_total_weights"].copy()
    relative_time_trace_ms = simulation_data["relative_time_trace_ms"].copy()
    presynaptic_event_count_trace = simulation_data["presynaptic_event_count_trace"].copy()
    postsynaptic_event_count_trace = simulation_data["postsynaptic_event_count_trace"].copy()
    initial_synaptic_weights = simulation_data["initial_synaptic_weights"].copy()
    final_synaptic_weights = simulation_data["final_synaptic_weights"].copy()
    input_group_labels = simulation_data["input_group_labels"].copy()

run_start_time_ms = run_metadata["run_start_time_ms"]
run_duration_ms = run_metadata["run_duration_ms"]
voltage_lower_bound = run_metadata["voltage_lower_bound"]
voltage_upper_bound = run_metadata["voltage_upper_bound"]
show_final_voltage_plot = run_metadata["show_final_voltage_plot"]
show_final_synaptic_weights_plot = run_metadata["show_final_synaptic_weights_plot"]
show_start_vs_final_synaptic_weights_plot = run_metadata["show_start_vs_final_synaptic_weights_plot"]
show_postsynaptic_noise_cross_correlation_plot = run_metadata["show_postsynaptic_noise_cross_correlation_plot"]
show_windowed_voltage_plot = run_metadata["show_windowed_voltage_plot"]
show_shared_noise_line = run_metadata["show_shared_noise_line"]
needs_presynaptic_event_data = run_metadata["needs_presynaptic_event_data"]
needs_postsynaptic_event_data = run_metadata["needs_postsynaptic_event_data"]
cross_correlation_window_ms = run_metadata["cross_correlation_window_ms"]
cross_correlation_plot_window_ms = run_metadata["cross_correlation_plot_window_ms"]
window_duration_ms = run_metadata["window_duration_ms"]
run_statistics = run_metadata["run_statistics"]
synapse_indices = np.arange(run_metadata["synapse_count"])
presynaptic_colormap = plt.cm.viridis
neuron = SimpleNamespace(
    synaptic_weights=final_synaptic_weights,
    input_group_labels=input_group_labels,
    weight_ceiling=run_metadata["weight_ceiling"],
    synapse_count=run_metadata["synapse_count"],
    time_step_ms=run_metadata["time_step_ms"],
)

# Optional final voltage figure
# -----------------------------

if show_final_voltage_plot:
    final_voltage_figure, final_voltage_axis = plt.subplots(figsize=(11, 4.5))
    final_voltage_axis.plot(voltage_time_ms, membrane_voltage_trace, color="black", linewidth=1.2, label="Membrane voltage")

    final_noise_axis = None
    if show_shared_noise_line:
        final_noise_axis = final_voltage_axis.twinx()
        final_noise_axis.plot(
            voltage_time_ms,
            correlated_group_noise_trace,
            color="tab:blue",
            linewidth=1.0,
            alpha=0.85,
            label="Correlated group noise",
        )

    final_presynaptic_weight_normalizer = plt.Normalize(vmin=0.0, vmax=1.0)
    if needs_presynaptic_event_data and presynaptic_event_total_weights.size > 0:
        final_weight_min = float(np.min(presynaptic_event_total_weights))
        final_weight_max = float(np.max(presynaptic_event_total_weights))
        if np.isclose(final_weight_min, final_weight_max):
            final_weight_max = final_weight_min + 1e-9

        final_presynaptic_weight_normalizer = plt.Normalize(
            vmin=final_weight_min,
            vmax=final_weight_max,
        )

        final_presynaptic_line_colors = presynaptic_colormap(
            final_presynaptic_weight_normalizer(presynaptic_event_total_weights)
        )
        final_voltage_axis.vlines(
            presynaptic_event_times_ms,
            voltage_lower_bound,
            voltage_upper_bound,
            colors=final_presynaptic_line_colors,
            alpha=0.55,
            linewidth=1.0,
            label="Presynaptic event (weight-colored)",
        )

    if needs_postsynaptic_event_data and postsynaptic_spike_times_ms.size > 0:
        final_voltage_axis.vlines(
            postsynaptic_spike_times_ms,
            voltage_lower_bound,
            voltage_upper_bound,
            colors="tab:red",
            alpha=0.35,
            linewidth=0.8,
            label="Postsynaptic spike",
        )

    final_voltage_axis.set_title("Membrane Voltage Over Time (Final)")
    final_voltage_axis.set_xlabel("Time (ms)")
    final_voltage_axis.set_ylabel("Membrane Voltage (mV)")

    if final_noise_axis is not None:
        final_noise_axis.set_ylabel("Correlated Group Noise", color="tab:blue")
        final_noise_axis.tick_params(axis="y", labelcolor="tab:blue")

    final_voltage_axis.set_xlim(0, max(10, voltage_time_ms[-1] if voltage_time_ms.size > 0 else 10))
    final_voltage_axis.set_ylim(voltage_lower_bound, voltage_upper_bound)
    final_voltage_axis.grid(alpha=0.3)

    voltage_handles, voltage_labels = final_voltage_axis.get_legend_handles_labels()
    if final_noise_axis is not None:
        noise_handles, noise_labels = final_noise_axis.get_legend_handles_labels()
        merged_handles = voltage_handles + noise_handles
        merged_labels = voltage_labels + noise_labels
    else:
        merged_handles = voltage_handles
        merged_labels = voltage_labels

    if merged_handles:
        final_voltage_axis.legend(merged_handles, merged_labels, loc="upper right")

    if needs_presynaptic_event_data:
        final_presynaptic_scalar_mappable = plt.cm.ScalarMappable(
            norm=final_presynaptic_weight_normalizer,
            cmap=presynaptic_colormap,
        )
        final_presynaptic_scalar_mappable.set_array([])
        final_voltage_figure.colorbar(
            final_presynaptic_scalar_mappable,
            ax=final_voltage_axis,
            label="Total weight of active presynaptic synapses",
        )

    plt.show()

# Optional first/last X ms voltage figure
# -------------------------------------------

window_duration_ms = 2000

if show_windowed_voltage_plot and voltage_time_ms.size > 0:
    relative_voltage_time_ms = np.asarray(voltage_time_ms) - run_start_time_ms
    membrane_voltage_array = np.asarray(membrane_voltage_trace)
    correlated_group_noise_array = np.asarray(correlated_group_noise_trace)

    first_window_end_ms = min(window_duration_ms, run_duration_ms)
    last_window_start_ms = max(0.0, run_duration_ms - window_duration_ms)

    first_window_mask = relative_voltage_time_ms <= first_window_end_ms
    last_window_mask = relative_voltage_time_ms >= last_window_start_ms

    windowed_figure, windowed_axes = plt.subplots(2, 1, figsize=(11, 7), sharey=True)

    first_axis = windowed_axes[0]
    first_axis.plot(
        relative_voltage_time_ms[first_window_mask],
        membrane_voltage_array[first_window_mask],
        color="black",
        linewidth=1.2,
        label="Membrane voltage",
    )

    first_noise_axis = None
    if show_shared_noise_line:
        first_noise_axis = first_axis.twinx()
        first_noise_axis.plot(
            relative_voltage_time_ms[first_window_mask],
            correlated_group_noise_array[first_window_mask],
            color="tab:blue",
            linewidth=1.0,
            alpha=0.85,
            label="Correlated group noise (delta Hz)",
        )

    first_axis.set_title(f"Membrane Voltage: First {window_duration_ms:.0f} ms")
    first_axis.set_xlim(0.0, max(first_window_end_ms, 1.0))
    first_axis.set_ylim(voltage_lower_bound, voltage_upper_bound)
    first_axis.set_ylabel("Membrane Voltage (mV)")
    if first_noise_axis is not None:
        first_noise_axis.set_ylabel("Correlated Group Noise (delta Hz)", color="tab:blue")
        first_noise_axis.tick_params(axis="y", labelcolor="tab:blue")
    first_axis.grid(alpha=0.3)

    last_axis = windowed_axes[1]
    last_axis.plot(
        relative_voltage_time_ms[last_window_mask],
        membrane_voltage_array[last_window_mask],
        color="black",
        linewidth=1.2,
        label="Membrane voltage",
    )

    last_noise_axis = None
    if show_shared_noise_line:
        last_noise_axis = last_axis.twinx()
        last_noise_axis.plot(
            relative_voltage_time_ms[last_window_mask],
            correlated_group_noise_array[last_window_mask],
            color="tab:blue",
            linewidth=1.0,
            alpha=0.85,
            label="Correlated group noise (delta Hz)",
        )

    last_axis.set_title(f"Membrane Voltage: Last {window_duration_ms:.0f} ms")
    last_axis.set_xlim(last_window_start_ms, max(run_duration_ms, last_window_start_ms + 1.0))
    last_axis.set_ylim(voltage_lower_bound, voltage_upper_bound)
    last_axis.set_xlabel("Time Since Start of Run (ms)")
    last_axis.set_ylabel("Membrane Voltage (mV)")
    if last_noise_axis is not None:
        last_noise_axis.set_ylabel("Correlated Group Noise (delta Hz)", color="tab:blue")
        last_noise_axis.tick_params(axis="y", labelcolor="tab:blue")
    last_axis.grid(alpha=0.3)

    if needs_presynaptic_event_data and presynaptic_event_total_weights.size > 0:
        relative_presynaptic_event_times_ms = np.asarray(presynaptic_event_times_ms) - run_start_time_ms
        presynaptic_event_weights = np.asarray(presynaptic_event_total_weights)

        presynaptic_weight_min = float(np.min(presynaptic_event_weights))
        presynaptic_weight_max = float(np.max(presynaptic_event_weights))
        if np.isclose(presynaptic_weight_min, presynaptic_weight_max):
            presynaptic_weight_max = presynaptic_weight_min + 1e-9

        windowed_presynaptic_normalizer = plt.Normalize(
            vmin=presynaptic_weight_min,
            vmax=presynaptic_weight_max,
        )

        first_presynaptic_mask = relative_presynaptic_event_times_ms <= first_window_end_ms
        if np.any(first_presynaptic_mask):
            first_presynaptic_colors = presynaptic_colormap(
                windowed_presynaptic_normalizer(presynaptic_event_weights[first_presynaptic_mask])
            )
            first_axis.vlines(
                relative_presynaptic_event_times_ms[first_presynaptic_mask],
                voltage_lower_bound,
                voltage_upper_bound,
                colors=first_presynaptic_colors,
                alpha=0.55,
                linewidth=1.0,
                label="Presynaptic event (weight-colored)",
            )

        last_presynaptic_mask = relative_presynaptic_event_times_ms >= last_window_start_ms
        if np.any(last_presynaptic_mask):
            last_presynaptic_colors = presynaptic_colormap(
                windowed_presynaptic_normalizer(presynaptic_event_weights[last_presynaptic_mask])
            )
            last_axis.vlines(
                relative_presynaptic_event_times_ms[last_presynaptic_mask],
                voltage_lower_bound,
                voltage_upper_bound,
                colors=last_presynaptic_colors,
                alpha=0.55,
                linewidth=1.0,
                label="Presynaptic event (weight-colored)",
            )

        windowed_presynaptic_scalar_mappable = plt.cm.ScalarMappable(
            norm=windowed_presynaptic_normalizer,
            cmap=presynaptic_colormap,
        )
        windowed_presynaptic_scalar_mappable.set_array([])
        windowed_figure.colorbar(
            windowed_presynaptic_scalar_mappable,
            ax=windowed_axes,
            label="Total weight of active presynaptic synapses",
        )

    if needs_postsynaptic_event_data and postsynaptic_spike_times_ms.size > 0:
        relative_postsynaptic_spike_times_ms = np.asarray(postsynaptic_spike_times_ms) - run_start_time_ms

        first_postsynaptic_mask = relative_postsynaptic_spike_times_ms <= first_window_end_ms
        if np.any(first_postsynaptic_mask):
            first_axis.vlines(
                relative_postsynaptic_spike_times_ms[first_postsynaptic_mask],
                voltage_lower_bound,
                voltage_upper_bound,
                colors="tab:red",
                alpha=0.35,
                linewidth=0.8,
                label="Postsynaptic spike",
            )

        last_postsynaptic_mask = relative_postsynaptic_spike_times_ms >= last_window_start_ms
        if np.any(last_postsynaptic_mask):
            last_axis.vlines(
                relative_postsynaptic_spike_times_ms[last_postsynaptic_mask],
                voltage_lower_bound,
                voltage_upper_bound,
                colors="tab:red",
                alpha=0.35,
                linewidth=0.8,
                label="Postsynaptic spike",
            )

    first_voltage_handles, first_voltage_labels = first_axis.get_legend_handles_labels()
    if first_noise_axis is not None:
        first_noise_handles, first_noise_labels = first_noise_axis.get_legend_handles_labels()
        first_merged_handles = first_voltage_handles + first_noise_handles
        first_merged_labels = first_voltage_labels + first_noise_labels
    else:
        first_merged_handles = first_voltage_handles
        first_merged_labels = first_voltage_labels

    if first_merged_handles:
        first_axis.legend(first_merged_handles, first_merged_labels, loc="upper right")

    last_voltage_handles, last_voltage_labels = last_axis.get_legend_handles_labels()
    if last_noise_axis is not None:
        last_noise_handles, last_noise_labels = last_noise_axis.get_legend_handles_labels()
        last_merged_handles = last_voltage_handles + last_noise_handles
        last_merged_labels = last_voltage_labels + last_noise_labels
    else:
        last_merged_handles = last_voltage_handles
        last_merged_labels = last_voltage_labels

    if last_merged_handles:
        last_axis.legend(last_merged_handles, last_merged_labels, loc="upper right")

    windowed_figure.tight_layout()
    plt.show()

# Optional final weight figure
# -----------------------------

if show_final_synaptic_weights_plot:
    final_weight_figure, final_weight_axis = plt.subplots(figsize=(11, 4.5))
    final_weight_scatter = final_weight_axis.scatter(
        synapse_indices,
        neuron.synaptic_weights,
        c=neuron.synaptic_weights,
        cmap="plasma",
        vmin=0.0,
        vmax=neuron.weight_ceiling,
        s=28,
    )
    final_weight_axis.set_title("Synaptic Weights (Final)")
    final_weight_axis.set_xlabel("Synapse Index")
    final_weight_axis.set_ylabel("Synaptic Weight")
    final_weight_axis.set_xlim(-0.5, neuron.synapse_count - 0.5)
    final_weight_axis.set_ylim(0.0, neuron.weight_ceiling * 1.05)
    final_weight_axis.grid(alpha=0.3)
    final_weight_figure.colorbar(final_weight_scatter, ax=final_weight_axis, label="Synaptic weight")
    plt.show()

# Optional start-vs-final synaptic weight scatter figure
# ----------------------------------------------------------

if show_start_vs_final_synaptic_weights_plot:
    start_final_figure, start_final_axis = plt.subplots(figsize=(8, 7))

    group_1_plot_mask = neuron.input_group_labels == 1
    group_2_plot_mask = neuron.input_group_labels == 2

    if np.any(group_1_plot_mask):
        start_final_axis.scatter(
            initial_synaptic_weights[group_1_plot_mask],
            neuron.synaptic_weights[group_1_plot_mask],
            s=28,
            alpha=0.8,
            color="tab:blue",
            label="Group 1",
        )

    if np.any(group_2_plot_mask):
        start_final_axis.scatter(
            initial_synaptic_weights[group_2_plot_mask],
            neuron.synaptic_weights[group_2_plot_mask],
            s=28,
            alpha=0.8,
            color="tab:orange",
            label="Group 2",
        )

    diagonal_min = 0.0

    start_final_axis.set_title("Starting vs Final Synaptic Weights")
    start_final_axis.set_xlabel("Starting synaptic weight")
    start_final_axis.set_ylabel("Final synaptic weight")
    start_final_axis.set_xlim(diagonal_min, initial_synaptic_weights.max() * 1.1)
    start_final_axis.set_ylim(diagonal_min, neuron.synaptic_weights.max() * 1.1)
    start_final_axis.grid(alpha=0.3)
    start_final_axis.legend(loc="best")
    plt.show()

# Optional cross-correlation figure
# ----------------------------------------------------------

if show_postsynaptic_noise_cross_correlation_plot:
    correlated_group_noise_array = np.asarray(correlated_group_noise_trace)

    cross_correlation_window_ms = min(cross_correlation_window_ms, run_duration_ms)

    first_cross_correlation_mask = relative_time_trace_ms <= cross_correlation_window_ms
    last_cross_correlation_mask = relative_time_trace_ms >= (run_duration_ms - cross_correlation_window_ms)

    cross_correlation_max_lag_ms = min(cross_correlation_plot_window_ms, cross_correlation_window_ms)
    cross_correlation_max_lag_samples = max(1, int(round(cross_correlation_max_lag_ms / neuron.time_step_ms)))

    from plotting_statistics_utils import compute_normalized_cross_correlation

    postsynaptic_event_count_trace_for_correlation = np.asarray(postsynaptic_event_count_trace, dtype=float)

    first_lags_samples, first_cross_correlation_values = compute_normalized_cross_correlation(
        correlated_group_noise_array[first_cross_correlation_mask],
        postsynaptic_event_count_trace_for_correlation[first_cross_correlation_mask],
        cross_correlation_max_lag_samples,
    )
    last_lags_samples, last_cross_correlation_values = compute_normalized_cross_correlation(
        correlated_group_noise_array[last_cross_correlation_mask],
        postsynaptic_event_count_trace_for_correlation[last_cross_correlation_mask],
        cross_correlation_max_lag_samples,
    )



    first_lags_ms = first_lags_samples * neuron.time_step_ms
    last_lags_ms = last_lags_samples * neuron.time_step_ms

    cross_correlation_figure, cross_correlation_axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    first_cross_correlation_axis = cross_correlation_axes[0]
    first_cross_correlation_axis.plot(first_lags_ms, first_cross_correlation_values, color="tab:blue", linewidth=1.5)
    first_cross_correlation_axis.axhline(0.0, color="gray", linestyle="--", linewidth=0.9)
    first_cross_correlation_axis.axvline(0.0, color="gray", linestyle=":", linewidth=0.9)
    first_cross_correlation_axis.set_title(f"Cross-correlation: First {cross_correlation_window_ms:.0f} ms")
    first_cross_correlation_axis.set_ylabel("Correlation")
    first_cross_correlation_axis.grid(alpha=0.3)

    last_cross_correlation_axis = cross_correlation_axes[1]
    last_cross_correlation_axis.plot(last_lags_ms, last_cross_correlation_values, color="tab:orange", linewidth=1.5)
    last_cross_correlation_axis.axhline(0.0, color="gray", linestyle="--", linewidth=0.9)
    last_cross_correlation_axis.axvline(0.0, color="gray", linestyle=":", linewidth=0.9)
    last_cross_correlation_axis.set_title(f"Cross-correlation: Last {cross_correlation_window_ms:.0f} ms")
    last_cross_correlation_axis.set_xlabel("Lag (ms)")
    last_cross_correlation_axis.set_ylabel("Correlation")
    last_cross_correlation_axis.grid(alpha=0.3)

    cross_correlation_figure.tight_layout()
    plt.show()
