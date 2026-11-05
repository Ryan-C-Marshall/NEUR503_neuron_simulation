#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from dataclasses import dataclass

try:
    from IPython.display import display as ipython_display
except Exception:
    ipython_display = None

@dataclass
class TraceConfig:
    simulation_duration_ms: float
    stats_window_duration_ms: float = 5000.0
    window_duration_ms: float = 1000.0
    record_presynaptic_event_lines: bool = False
    record_postsynaptic_spike_lines: bool = True
    record_shared_noise_trace: bool = True


def select_monitored_neurons(layer_sizes, sample_count=5, seed=42):
    rng = np.random.default_rng(seed)
    monitored_neurons_by_layer = {}
    for layer_index, layer_size in enumerate(layer_sizes):
        if layer_size <= 0:
            monitored_neurons_by_layer[layer_index] = np.array([], dtype=int)
            continue
        sample_size = min(sample_count, layer_size)
        sampled_indices = np.sort(rng.choice(layer_size, size=sample_size, replace=False).astype(int))
        monitored_neurons_by_layer[layer_index] = sampled_indices
    return monitored_neurons_by_layer


def _create_neuron_record(neuron, trace_config):
    voltage_lower_bound = min(float(neuron.resting_voltage), float(neuron.reset_voltage)) - 2.0
    voltage_upper_bound = float(neuron.excitatory_reversal_voltage) + 2.0
    return {
        "run_start_time_ms": float(neuron.elapsed_time_ms),
        "time_ms": [],
        "relative_time_ms": [],
        "membrane_voltage_trace": [],
        "correlated_group_noise_trace": [],
        "postsynaptic_spike_times_ms": np.array([], dtype=float),
        "presynaptic_event_times_ms": [],
        "presynaptic_event_total_weights": [],
        "presynaptic_event_count_trace": [],
        "postsynaptic_event_count_trace": [],
        "total_presynaptic_event_count": 0,
        "total_postsynaptic_event_count": 0,
        "initial_synaptic_weights": neuron.synaptic_weights.copy(),
        "final_synaptic_weights": None,
        "input_group_labels": None if neuron.input_group_labels is None else np.asarray(neuron.input_group_labels).copy(),
        "weight_ceiling": float(neuron.weight_ceiling),
        "synapse_count": int(neuron.synpase_count),
        "time_step_ms": float(neuron.time_step_ms),
        "voltage_lower_bound": voltage_lower_bound,
        "voltage_upper_bound": voltage_upper_bound,
        "run_statistics": {},
    }


def _append_neuron_record(neuron_record, simulation_data, neuron, trace_config):
    current_time_ms = float(neuron.elapsed_time_ms)
    relative_time_ms = current_time_ms - float(neuron_record["run_start_time_ms"])

    presynaptic_spike_events = np.asarray(simulation_data["presynaptic_spike_events"], dtype=bool)
    current_weights = np.asarray(simulation_data["synaptic_weights"], dtype=float)
    presynaptic_event_count = int(np.count_nonzero(presynaptic_spike_events))
    postsynaptic_event_count = int(bool(simulation_data["postsynaptic_spike"]))

    neuron_record["time_ms"].append(current_time_ms)
    neuron_record["relative_time_ms"].append(relative_time_ms)
    neuron_record["membrane_voltage_trace"].append(float(simulation_data["membrane_voltage"]))
    neuron_record["presynaptic_event_count_trace"].append(presynaptic_event_count)
    neuron_record["postsynaptic_event_count_trace"].append(postsynaptic_event_count)
    neuron_record["total_presynaptic_event_count"] += presynaptic_event_count
    neuron_record["total_postsynaptic_event_count"] += postsynaptic_event_count

    if trace_config.record_shared_noise_trace:
        neuron_record["correlated_group_noise_trace"].append(float(simulation_data.get("correlated_group_noise", 0.0)))

    if trace_config.record_postsynaptic_spike_lines:
        neuron_record["postsynaptic_spike_times_ms"] = np.asarray(
            simulation_data.get("postsynaptic_spike_events", neuron_record["postsynaptic_spike_times_ms"]),
            dtype=float,
        )

    if trace_config.record_presynaptic_event_lines and presynaptic_event_count > 0:
        neuron_record["presynaptic_event_times_ms"].append(current_time_ms)
        active_weights = current_weights[presynaptic_spike_events]
        neuron_record["presynaptic_event_total_weights"].append(float(np.sum(active_weights)))


def _windowed_average_from_counts(count_trace, mask, dt_ms):
    duration_ms = max(float(np.sum(mask)) * dt_ms, 1e-12)
    if duration_ms <= 0:
        return 0.0
    return float(np.sum(count_trace[mask]) / duration_ms)


def _finalize_neuron_record(neuron_record, neuron, trace_config):
    relative_time_trace_ms = np.asarray(neuron_record["relative_time_ms"], dtype=float)
    presynaptic_event_count_trace = np.asarray(neuron_record["presynaptic_event_count_trace"], dtype=float)
    postsynaptic_event_count_trace = np.asarray(neuron_record["postsynaptic_event_count_trace"], dtype=float)

    run_duration_ms = max(float(neuron.elapsed_time_ms) - float(neuron_record["run_start_time_ms"]), 1e-12)
    neuron_record["run_duration_ms"] = run_duration_ms

    first_stats_mask = relative_time_trace_ms <= float(trace_config.stats_window_duration_ms)
    last_stats_mask = relative_time_trace_ms >= (run_duration_ms - float(trace_config.stats_window_duration_ms))

    dt_ms = float(neuron_record["time_step_ms"])
    first_window_avg_presynaptic_events_per_ms = _windowed_average_from_counts(
        presynaptic_event_count_trace,
        first_stats_mask,
        dt_ms,
    )
    first_window_avg_postsynaptic_events_per_ms = _windowed_average_from_counts(
        postsynaptic_event_count_trace,
        first_stats_mask,
        dt_ms,
    )
    last_window_avg_presynaptic_events_per_ms = _windowed_average_from_counts(
        presynaptic_event_count_trace,
        last_stats_mask,
        dt_ms,
    )
    last_window_avg_postsynaptic_events_per_ms = _windowed_average_from_counts(
        postsynaptic_event_count_trace,
        last_stats_mask,
        dt_ms,
    )

    run_statistics = {
        "Average presynaptic events per ms": neuron_record["total_presynaptic_event_count"] / run_duration_ms,
        "Average postsynaptic events per ms": neuron_record["total_postsynaptic_event_count"] / run_duration_ms,
        "Number of postsynaptic events over the entire run": neuron_record["total_postsynaptic_event_count"],
        f"Average presynaptic events per ms (first {trace_config.stats_window_duration_ms:.1f} ms)": first_window_avg_presynaptic_events_per_ms,
        f"Average postsynaptic events per ms (first {trace_config.stats_window_duration_ms:.1f} ms)": first_window_avg_postsynaptic_events_per_ms,
        f"Average presynaptic events per ms (last {trace_config.stats_window_duration_ms:.1f} ms)": last_window_avg_presynaptic_events_per_ms,
        f"Average postsynaptic events per ms (last {trace_config.stats_window_duration_ms:.1f} ms)": last_window_avg_postsynaptic_events_per_ms,
    }

    group_labels = neuron_record["input_group_labels"]
    if group_labels is not None and np.asarray(group_labels).size > 0:
        for group_label in np.unique(group_labels):
            group_mask = group_labels == group_label
            if np.any(group_mask):
                run_statistics[f"Final average group {int(group_label)} synaptic weight"] = float(
                    np.mean(neuron.synaptic_weights[group_mask])
                )

    neuron_record["run_statistics"] = run_statistics
    neuron_record["final_synaptic_weights"] = neuron.synaptic_weights.copy()
    neuron_record["relative_time_ms"] = relative_time_trace_ms
    neuron_record["time_ms"] = np.asarray(neuron_record["time_ms"], dtype=float)
    neuron_record["membrane_voltage_trace"] = np.asarray(neuron_record["membrane_voltage_trace"], dtype=float)
    neuron_record["correlated_group_noise_trace"] = np.asarray(neuron_record["correlated_group_noise_trace"], dtype=float)
    neuron_record["presynaptic_event_times_ms"] = np.asarray(neuron_record["presynaptic_event_times_ms"], dtype=float)
    neuron_record["presynaptic_event_total_weights"] = np.asarray(neuron_record["presynaptic_event_total_weights"], dtype=float)
    neuron_record["presynaptic_event_count_trace"] = presynaptic_event_count_trace
    neuron_record["postsynaptic_event_count_trace"] = postsynaptic_event_count_trace


def run_single_neuron_simulation_with_recording(
    neuron,
    trace_config,
    presynaptic_event_provider=None,
):
    neuron_record = _create_neuron_record(neuron, trace_config)
    run_start_time_ms = float(neuron_record["run_start_time_ms"])

    while (float(neuron.elapsed_time_ms) - run_start_time_ms) < float(trace_config.simulation_duration_ms):
        if presynaptic_event_provider is None:
            simulation_data = neuron.tick()
        else:
            simulation_data = neuron.tick(presynaptic_event_provider())
        _append_neuron_record(neuron_record, simulation_data, neuron, trace_config)

    _finalize_neuron_record(neuron_record, neuron, trace_config)
    return neuron_record


def run_multilayer_simulation_with_recording(
    neuron_layers,
    input_generator,
    time_step_ms,
    trace_config,
    monitored_neurons_by_layer,
    print_times=False,
    show_live_voltage_plot=False,
    live_voltage_plot_update_interval_ms=500.0,
    live_voltage_plot_max_columns=3,
    close_live_voltage_plots_on_finish=True,
    show_live_synaptic_weights_plot=False,
    live_weight_plot_update_interval_ms=500.0,
    live_weight_plot_max_columns=3,
    close_live_weight_plots_on_finish=True,
):
    monitored_records_by_layer = {}
    monitored_sets_by_layer = {}
    layer_spike_counts = {layer_index: 0 for layer_index in range(len(neuron_layers))}

    for layer_index, neuron_layer in enumerate(neuron_layers):
        monitored_indices = np.asarray(monitored_neurons_by_layer.get(layer_index, []), dtype=int)
        monitored_sets_by_layer[layer_index] = set(monitored_indices.tolist())
        monitored_records_by_layer[layer_index] = {}

        for neuron_index in monitored_indices:
            monitored_records_by_layer[layer_index][int(neuron_index)] = _create_neuron_record(
                neuron_layer[int(neuron_index)],
                trace_config,
            )

    live_weight_plot_handles_by_layer = None
    if show_live_synaptic_weights_plot:
        live_weight_plot_handles_by_layer = _initialize_live_weight_plot_handles(
            neuron_layers,
            monitored_neurons_by_layer,
            max_columns=live_weight_plot_max_columns,
        )

    live_voltage_plot_handles_by_layer = None
    if show_live_voltage_plot:
        live_voltage_plot_handles_by_layer = _initialize_live_voltage_plot_handles(
            monitored_records_by_layer,
            max_columns=live_voltage_plot_max_columns,
        )

    elapsed_time_ms = 0.0
    while elapsed_time_ms < float(trace_config.simulation_duration_ms):
        if print_times:
            print(f"Elapsed time: {elapsed_time_ms:.1f} ms / {trace_config.simulation_duration_ms:.1f} ms")
            
        previous_layer_spike_events = None

        for layer_index, neuron_layer in enumerate(neuron_layers):
            postsynaptic_spike_events = []

            for neuron_index, neuron in enumerate(neuron_layer):
                if layer_index == 0:
                    simulation_data = neuron.tick(input_generator.generate_next_activity())
                else:
                    simulation_data = neuron.tick(previous_layer_spike_events)

                postsynaptic_spike_flag = bool(simulation_data["postsynaptic_spike"])
                postsynaptic_spike_events.append(postsynaptic_spike_flag)
                layer_spike_counts[layer_index] += int(postsynaptic_spike_flag)

                if neuron_index in monitored_sets_by_layer[layer_index]:
                    neuron_record = monitored_records_by_layer[layer_index][neuron_index]
                    _append_neuron_record(neuron_record, simulation_data, neuron, trace_config)

            previous_layer_spike_events = np.asarray(postsynaptic_spike_events, dtype=bool)

        if show_live_synaptic_weights_plot and live_weight_plot_handles_by_layer:
            should_refresh_live_weights = (
                (elapsed_time_ms % float(live_weight_plot_update_interval_ms)) < float(time_step_ms)
                or (elapsed_time_ms + float(time_step_ms)) >= float(trace_config.simulation_duration_ms)
            )
            if should_refresh_live_weights:
                _update_live_weight_plot_handles(
                    neuron_layers,
                    live_weight_plot_handles_by_layer,
                )

        if show_live_voltage_plot and live_voltage_plot_handles_by_layer:
            should_refresh_live_voltage = (
                (elapsed_time_ms % float(live_voltage_plot_update_interval_ms)) < float(time_step_ms)
                or (elapsed_time_ms + float(time_step_ms)) >= float(trace_config.simulation_duration_ms)
            )
            if should_refresh_live_voltage:
                _update_live_voltage_plot_handles(
                    monitored_records_by_layer,
                    live_voltage_plot_handles_by_layer,
                )

        elapsed_time_ms += float(time_step_ms)

    for layer_index, neuron_records in monitored_records_by_layer.items():
        for neuron_index, neuron_record in neuron_records.items():
            neuron = neuron_layers[layer_index][neuron_index]
            _finalize_neuron_record(neuron_record, neuron, trace_config)

    if close_live_weight_plots_on_finish and live_weight_plot_handles_by_layer:
        _close_live_weight_plot_handles(live_weight_plot_handles_by_layer)

    if close_live_voltage_plots_on_finish and live_voltage_plot_handles_by_layer:
        _close_live_voltage_plot_handles(live_voltage_plot_handles_by_layer)

    return {
        "monitored_records_by_layer": monitored_records_by_layer,
        "monitored_neurons_by_layer": monitored_neurons_by_layer,
        "layer_spike_counts": layer_spike_counts,
        "simulation_duration_ms": float(trace_config.simulation_duration_ms),
    }


def _initialize_live_weight_plot_handles(neuron_layers, monitored_neurons_by_layer, max_columns=3):
    live_weight_plot_handles_by_layer = {}

    for layer_index, neuron_layer in enumerate(neuron_layers):
        monitored_indices = np.asarray(monitored_neurons_by_layer.get(layer_index, []), dtype=int)
        if monitored_indices.size == 0:
            continue

        monitored_indices = sorted(monitored_indices.tolist())
        figure, axes = _create_facet_axes(
            len(monitored_indices),
            figsize_per_axis=(5.0, 3.8),
            max_columns=max_columns,
        )

        plot_items = []
        for axis, neuron_index in zip(axes, monitored_indices):
            neuron = neuron_layer[neuron_index]
            synapse_indices = np.arange(neuron.synpase_count)
            current_weights = np.asarray(neuron.synaptic_weights, dtype=float)

            scatter = axis.scatter(
                synapse_indices,
                current_weights,
                c=current_weights,
                cmap="plasma",
                vmin=0.0,
                vmax=float(neuron.weight_ceiling),
                s=18,
            )
            axis.set_title(_build_live_weight_axis_title(neuron_index, neuron))
            axis.set_xlabel("Synapse Index")
            axis.set_ylabel("Weight")
            axis.set_xlim(-0.5, neuron.synpase_count - 0.5)
            axis.set_ylim(0.0, float(neuron.weight_ceiling) * 1.05)
            axis.grid(alpha=0.3)

            plot_items.append(
                {
                    "neuron_index": int(neuron_index),
                    "synapse_indices": synapse_indices,
                    "scatter": scatter,
                    "axis": axis,
                }
            )

        for axis in axes[len(monitored_indices):]:
            axis.set_visible(False)

        figure.suptitle(f"Layer {layer_index + 1}: Live Synaptic Weights", y=1.02)
        figure.tight_layout()

        display_handle = None
        if ipython_display is not None:
            display_handle = ipython_display(figure, display_id=True)

        live_weight_plot_handles_by_layer[layer_index] = {
            "figure": figure,
            "display_handle": display_handle,
            "plot_items": plot_items,
        }

    return live_weight_plot_handles_by_layer


def _update_live_weight_plot_handles(neuron_layers, live_weight_plot_handles_by_layer):
    for layer_index, live_plot_handle in live_weight_plot_handles_by_layer.items():
        figure = live_plot_handle["figure"]
        for plot_item in live_plot_handle["plot_items"]:
            neuron_index = plot_item["neuron_index"]
            neuron = neuron_layers[layer_index][neuron_index]
            synapse_indices = plot_item["synapse_indices"]
            current_weights = np.asarray(neuron.synaptic_weights, dtype=float)

            plot_item["scatter"].set_offsets(np.column_stack((synapse_indices, current_weights)))
            plot_item["scatter"].set_array(current_weights)
            plot_item["axis"].set_title(_build_live_weight_axis_title(neuron_index, neuron))

        display_handle = live_plot_handle["display_handle"]
        if display_handle is not None:
            display_handle.update(figure)
        else:
            figure.canvas.draw_idle()
            plt.pause(0.001)


def _close_live_weight_plot_handles(live_weight_plot_handles_by_layer):
    for live_plot_handle in live_weight_plot_handles_by_layer.values():
        plt.close(live_plot_handle["figure"])


def _build_live_weight_axis_title(neuron_index, neuron):
    ltp_ltd_ratio = _get_ltp_ltd_ratio(neuron)
    firing_rate_error_hz = _get_firing_rate_error_hz(neuron)

    ratio_text = "n/a" if np.isnan(ltp_ltd_ratio) else f"{ltp_ltd_ratio:.3f}"
    error_text = "n/a" if np.isnan(firing_rate_error_hz) else f"{firing_rate_error_hz:+.2f}"
    return f"Neuron {neuron_index}\nLTD/LTP: {ratio_text} | Error: {error_text} Hz"


def _get_ltp_ltd_ratio(neuron):
    return neuron.ltd_step_size_ratio

def _get_firing_rate_error_hz(neuron):
    target_firing_rate_hz = getattr(neuron, "target_firing_rate_hz", None)
    recent_firing_rate_hz = getattr(neuron, "recent_firing_rate_hz", None)

    if target_firing_rate_hz is None or recent_firing_rate_hz is None:
        return np.nan

    return float(target_firing_rate_hz) - float(recent_firing_rate_hz)


def _initialize_live_voltage_plot_handles(monitored_records_by_layer, max_columns=3):
    live_voltage_plot_handles_by_layer = {}

    for layer_index, neuron_records in monitored_records_by_layer.items():
        neuron_indices = sorted(neuron_records.keys())
        if not neuron_indices:
            continue

        figure, axes = _create_facet_axes(
            len(neuron_indices),
            figsize_per_axis=(5.0, 3.8),
            max_columns=max_columns,
        )

        plot_items = []
        for axis, neuron_index in zip(axes, neuron_indices):
            neuron_record = neuron_records[neuron_index]
            (voltage_line,) = axis.plot([], [], color="black", linewidth=1.1)
            axis.set_title(f"Neuron {neuron_index}")
            axis.set_xlabel("Time (ms)")
            axis.set_ylabel("Membrane Voltage (mV)")
            axis.set_ylim(
                neuron_record["voltage_lower_bound"],
                neuron_record["voltage_upper_bound"],
            )
            axis.grid(alpha=0.3)

            plot_items.append(
                {
                    "neuron_index": int(neuron_index),
                    "axis": axis,
                    "voltage_line": voltage_line,
                    "run_start_time_ms": float(neuron_record["run_start_time_ms"]),
                }
            )

        for axis in axes[len(neuron_indices):]:
            axis.set_visible(False)

        figure.suptitle(f"Layer {layer_index + 1}: Live Voltage Traces", y=1.02)
        figure.tight_layout()

        display_handle = None
        if ipython_display is not None:
            display_handle = ipython_display(figure, display_id=True)

        live_voltage_plot_handles_by_layer[layer_index] = {
            "figure": figure,
            "display_handle": display_handle,
            "plot_items": plot_items,
        }

    return live_voltage_plot_handles_by_layer


def _update_live_voltage_plot_handles(monitored_records_by_layer, live_voltage_plot_handles_by_layer):
    for layer_index, live_plot_handle in live_voltage_plot_handles_by_layer.items():
        figure = live_plot_handle["figure"]
        neuron_records = monitored_records_by_layer.get(layer_index, {})

        for plot_item in live_plot_handle["plot_items"]:
            neuron_index = plot_item["neuron_index"]
            neuron_record = neuron_records.get(neuron_index)
            if neuron_record is None:
                continue

            time_values = neuron_record["time_ms"]
            voltage_values = neuron_record["membrane_voltage_trace"]
            plot_item["voltage_line"].set_data(time_values, voltage_values)

            if time_values:
                start_time_ms = plot_item["run_start_time_ms"]
                end_time_ms = float(time_values[-1])
                plot_item["axis"].set_xlim(start_time_ms, max(start_time_ms + 10.0, end_time_ms))

        display_handle = live_plot_handle["display_handle"]
        if display_handle is not None:
            display_handle.update(figure)
        else:
            figure.canvas.draw_idle()
            plt.pause(0.001)


def _close_live_voltage_plot_handles(live_voltage_plot_handles_by_layer):
    for live_plot_handle in live_voltage_plot_handles_by_layer.values():
        plt.close(live_plot_handle["figure"])


def _overlay_presynaptic_events(axis, neuron_record):
    if neuron_record["presynaptic_event_times_ms"].size == 0:
        return

    event_weights = neuron_record["presynaptic_event_total_weights"]
    weight_min = float(np.min(event_weights))
    weight_max = float(np.max(event_weights))
    if np.isclose(weight_min, weight_max):
        weight_max = weight_min + 1e-9

    color_norm = Normalize(vmin=weight_min, vmax=weight_max)
    line_colors = plt.get_cmap("viridis")(color_norm(event_weights))
    axis.vlines(
        neuron_record["presynaptic_event_times_ms"],
        neuron_record["voltage_lower_bound"],
        neuron_record["voltage_upper_bound"],
        colors=line_colors,
        alpha=0.50,
        linewidth=0.8,
    )


def _plot_voltage_on_axis(axis, neuron_record, show_shared_noise_line=True):
    axis.plot(
        neuron_record["time_ms"],
        neuron_record["membrane_voltage_trace"],
        color="black",
        linewidth=1.2,
        label="Membrane voltage",
    )
    axis.set_ylim(neuron_record["voltage_lower_bound"], neuron_record["voltage_upper_bound"])
    axis.grid(alpha=0.3)

    if neuron_record["postsynaptic_spike_times_ms"].size > 0:
        axis.vlines(
            neuron_record["postsynaptic_spike_times_ms"],
            neuron_record["voltage_lower_bound"],
            neuron_record["voltage_upper_bound"],
            colors="tab:red",
            alpha=0.35,
            linewidth=0.8,
        )

    if neuron_record["presynaptic_event_times_ms"].size > 0:
        _overlay_presynaptic_events(axis, neuron_record)

    noise_axis = None
    if show_shared_noise_line and neuron_record["correlated_group_noise_trace"].size == neuron_record["time_ms"].size:
        noise_axis = axis.twinx()
        noise_axis.plot(
            neuron_record["time_ms"],
            neuron_record["correlated_group_noise_trace"],
            color="tab:blue",
            linewidth=1.0,
            alpha=0.80,
            label="Correlated group noise",
        )
        noise_axis.tick_params(axis="y", labelcolor="tab:blue")

    return noise_axis


def plot_final_voltage(neuron_record, title="Membrane Voltage Over Time (Final)", show_shared_noise_line=True):
    figure, axis = plt.subplots(figsize=(11, 4.5))
    noise_axis = _plot_voltage_on_axis(axis, neuron_record, show_shared_noise_line=show_shared_noise_line)

    axis.set_title(title)
    axis.set_xlabel("Time (ms)")
    axis.set_ylabel("Membrane Voltage (mV)")
    max_time_ms = neuron_record["time_ms"][-1] if neuron_record["time_ms"].size > 0 else 10.0
    axis.set_xlim(0.0, max(10.0, float(max_time_ms)))

    if noise_axis is not None:
        noise_axis.set_ylabel("Correlated Group Noise", color="tab:blue")

    figure.tight_layout()
    plt.show()


def plot_windowed_voltage(
    neuron_record,
    window_duration_ms,
    show_shared_noise_line=True,
    title_prefix="Membrane Voltage",
):
    if neuron_record["time_ms"].size == 0:
        return

    relative_time_ms = neuron_record["time_ms"] - float(neuron_record["run_start_time_ms"])
    run_duration_ms = float(neuron_record["run_duration_ms"])
    first_window_end_ms = min(float(window_duration_ms), run_duration_ms)
    last_window_start_ms = max(0.0, run_duration_ms - float(window_duration_ms))

    first_window_mask = relative_time_ms <= first_window_end_ms
    last_window_mask = relative_time_ms >= last_window_start_ms

    figure, axes = plt.subplots(2, 1, figsize=(11, 7), sharey=True)
    first_axis = axes[0]
    last_axis = axes[1]

    first_axis.plot(
        relative_time_ms[first_window_mask],
        neuron_record["membrane_voltage_trace"][first_window_mask],
        color="black",
        linewidth=1.2,
    )
    first_axis.set_title(f"{title_prefix}: First {window_duration_ms:.0f} ms")
    first_axis.set_xlim(0.0, max(first_window_end_ms, 1.0))
    first_axis.set_ylim(neuron_record["voltage_lower_bound"], neuron_record["voltage_upper_bound"])
    first_axis.set_ylabel("Membrane Voltage (mV)")
    first_axis.grid(alpha=0.3)

    last_axis.plot(
        relative_time_ms[last_window_mask],
        neuron_record["membrane_voltage_trace"][last_window_mask],
        color="black",
        linewidth=1.2,
    )
    last_axis.set_title(f"{title_prefix}: Last {window_duration_ms:.0f} ms")
    last_axis.set_xlim(last_window_start_ms, max(run_duration_ms, last_window_start_ms + 1.0))
    last_axis.set_ylim(neuron_record["voltage_lower_bound"], neuron_record["voltage_upper_bound"])
    last_axis.set_ylabel("Membrane Voltage (mV)")
    last_axis.set_xlabel("Time Since Start of Run (ms)")
    last_axis.grid(alpha=0.3)

    if neuron_record["postsynaptic_spike_times_ms"].size > 0:
        relative_spikes = neuron_record["postsynaptic_spike_times_ms"] - float(neuron_record["run_start_time_ms"])
        first_spike_mask = relative_spikes <= first_window_end_ms
        last_spike_mask = relative_spikes >= last_window_start_ms

        if np.any(first_spike_mask):
            first_axis.vlines(
                relative_spikes[first_spike_mask],
                neuron_record["voltage_lower_bound"],
                neuron_record["voltage_upper_bound"],
                colors="tab:red",
                alpha=0.35,
                linewidth=0.8,
            )

        if np.any(last_spike_mask):
            last_axis.vlines(
                relative_spikes[last_spike_mask],
                neuron_record["voltage_lower_bound"],
                neuron_record["voltage_upper_bound"],
                colors="tab:red",
                alpha=0.35,
                linewidth=0.8,
            )

    if show_shared_noise_line and neuron_record["correlated_group_noise_trace"].size == neuron_record["time_ms"].size:
        first_noise_axis = first_axis.twinx()
        last_noise_axis = last_axis.twinx()

        first_noise_axis.plot(
            relative_time_ms[first_window_mask],
            neuron_record["correlated_group_noise_trace"][first_window_mask],
            color="tab:blue",
            linewidth=1.0,
            alpha=0.80,
        )
        first_noise_axis.set_ylabel("Correlated Group Noise", color="tab:blue")
        first_noise_axis.tick_params(axis="y", labelcolor="tab:blue")

        last_noise_axis.plot(
            relative_time_ms[last_window_mask],
            neuron_record["correlated_group_noise_trace"][last_window_mask],
            color="tab:blue",
            linewidth=1.0,
            alpha=0.80,
        )
        last_noise_axis.set_ylabel("Correlated Group Noise", color="tab:blue")
        last_noise_axis.tick_params(axis="y", labelcolor="tab:blue")

    figure.tight_layout()
    plt.show()


def plot_final_weights(neuron_record, title="Synaptic Weights (Final)"):
    if neuron_record["final_synaptic_weights"] is None:
        return

    synapse_indices = np.arange(neuron_record["synapse_count"])
    figure, axis = plt.subplots(figsize=(11, 4.5))
    scatter = axis.scatter(
        synapse_indices,
        neuron_record["final_synaptic_weights"],
        c=neuron_record["final_synaptic_weights"],
        cmap="plasma",
        vmin=0.0,
        vmax=neuron_record["weight_ceiling"],
        s=28,
    )
    axis.set_title(title)
    axis.set_xlabel("Synapse Index")
    axis.set_ylabel("Synaptic Weight")
    axis.set_xlim(-0.5, neuron_record["synapse_count"] - 0.5)
    axis.set_ylim(0.0, neuron_record["weight_ceiling"] * 1.05)
    axis.grid(alpha=0.3)
    figure.colorbar(scatter, ax=axis, label="Synaptic weight")
    figure.tight_layout()
    plt.show()


def plot_start_vs_final_weights(neuron_record, title="Starting vs Final Synaptic Weights"):
    if neuron_record["final_synaptic_weights"] is None:
        return

    initial_weights = np.asarray(neuron_record["initial_synaptic_weights"], dtype=float)
    final_weights = np.asarray(neuron_record["final_synaptic_weights"], dtype=float)
    group_labels = neuron_record.get("input_group_labels")

    figure, axis = plt.subplots(figsize=(8, 7))
    if group_labels is None:
        axis.scatter(initial_weights, final_weights, s=28, alpha=0.8, color="tab:blue", label="All synapses")
    else:
        color_cycle = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown"]
        for group_index, group_label in enumerate(np.unique(group_labels)):
            group_mask = group_labels == group_label
            if np.any(group_mask):
                axis.scatter(
                    initial_weights[group_mask],
                    final_weights[group_mask],
                    s=28,
                    alpha=0.8,
                    color=color_cycle[group_index % len(color_cycle)],
                    label=f"Group {int(group_label)}",
                )

    diagonal_max = float(neuron_record["weight_ceiling"])
    axis.set_title(title)
    axis.set_xlabel("Starting synaptic weight")
    axis.set_ylabel("Final synaptic weight")
    axis.set_xlim(0.0, diagonal_max * 1.02)
    axis.set_ylim(0.0, diagonal_max * 1.02)
    axis.grid(alpha=0.3)
    axis.legend(loc="best")
    figure.tight_layout()
    plt.show()


def _create_facet_axes(plot_count, figsize_per_axis=(5.5, 4.0), max_columns=3):
    plot_count = max(int(plot_count), 1)
    columns = min(max_columns, plot_count)
    rows = int(np.ceil(plot_count / columns))
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(figsize_per_axis[0] * columns, figsize_per_axis[1] * rows),
        squeeze=False,
    )
    flat_axes = axes.ravel()
    return figure, flat_axes


def plot_layer_faceted_final_voltage(
    monitored_records_by_layer,
    layer_index,
    show_shared_noise_line=True,
    max_columns=3,
):
    neuron_records = monitored_records_by_layer.get(layer_index, {})
    if not neuron_records:
        return

    neuron_indices = sorted(neuron_records.keys())
    figure, axes = _create_facet_axes(len(neuron_indices), max_columns=max_columns)

    for axis, neuron_index in zip(axes, neuron_indices):
        neuron_record = neuron_records[neuron_index]
        _plot_voltage_on_axis(axis, neuron_record, show_shared_noise_line=show_shared_noise_line)
        max_time_ms = neuron_record["time_ms"][-1] if neuron_record["time_ms"].size > 0 else 10.0
        axis.set_xlim(0.0, max(10.0, float(max_time_ms)))
        axis.set_title(f"Layer {layer_index + 1} Neuron {neuron_index}")
        axis.set_xlabel("Time (ms)")
        axis.set_ylabel("Membrane Voltage (mV)")

    for axis in axes[len(neuron_indices):]:
        axis.set_visible(False)

    figure.suptitle(f"Layer {layer_index + 1}: Final Voltage Traces", y=1.02)
    figure.tight_layout()
    plt.show()


def plot_layer_faceted_windowed_voltage(
    monitored_records_by_layer,
    layer_index,
    window_duration_ms,
    max_columns=3,
):
    neuron_records = monitored_records_by_layer.get(layer_index, {})
    if not neuron_records:
        return

    neuron_indices = sorted(neuron_records.keys())
    figure, axes = _create_facet_axes(len(neuron_indices), max_columns=max_columns)

    for axis, neuron_index in zip(axes, neuron_indices):
        neuron_record = neuron_records[neuron_index]
        if neuron_record["time_ms"].size == 0:
            continue
        relative_time_ms = neuron_record["time_ms"] - float(neuron_record["run_start_time_ms"])
        run_duration_ms = float(neuron_record["run_duration_ms"])
        window_start_ms = max(0.0, run_duration_ms - float(window_duration_ms))
        window_mask = relative_time_ms >= window_start_ms
        axis.plot(
            relative_time_ms[window_mask],
            neuron_record["membrane_voltage_trace"][window_mask],
            color="black",
            linewidth=1.2,
        )

        if neuron_record["postsynaptic_spike_times_ms"].size > 0:
            relative_spikes = neuron_record["postsynaptic_spike_times_ms"] - float(neuron_record["run_start_time_ms"])
            spike_mask = relative_spikes >= window_start_ms
            if np.any(spike_mask):
                axis.vlines(
                    relative_spikes[spike_mask],
                    neuron_record["voltage_lower_bound"],
                    neuron_record["voltage_upper_bound"],
                    colors="tab:red",
                    alpha=0.35,
                    linewidth=0.8,
                )

        axis.set_xlim(window_start_ms, max(run_duration_ms, window_start_ms + 1.0))
        axis.set_ylim(neuron_record["voltage_lower_bound"], neuron_record["voltage_upper_bound"])
        axis.set_title(f"Layer {layer_index + 1} Neuron {neuron_index}")
        axis.set_xlabel("Time Since Start (ms)")
        axis.set_ylabel("Membrane Voltage (mV)")
        axis.grid(alpha=0.3)

    for axis in axes[len(neuron_indices):]:
        axis.set_visible(False)

    figure.suptitle(
        f"Layer {layer_index + 1}: Last {float(window_duration_ms):.0f} ms Voltage",
        y=1.02,
    )
    figure.tight_layout()
    plt.show()


def plot_layer_faceted_final_weights(monitored_records_by_layer, layer_index, max_columns=3):
    neuron_records = monitored_records_by_layer.get(layer_index, {})
    if not neuron_records:
        return

    neuron_indices = sorted(neuron_records.keys())
    figure, axes = _create_facet_axes(len(neuron_indices), max_columns=max_columns)

    for axis, neuron_index in zip(axes, neuron_indices):
        neuron_record = neuron_records[neuron_index]
        if neuron_record["final_synaptic_weights"] is None:
            continue
        synapse_indices = np.arange(neuron_record["synapse_count"])
        axis.scatter(
            synapse_indices,
            neuron_record["final_synaptic_weights"],
            c=neuron_record["final_synaptic_weights"],
            cmap="plasma",
            vmin=0.0,
            vmax=neuron_record["weight_ceiling"],
            s=18,
        )
        axis.set_title(f"Layer {layer_index + 1} Neuron {neuron_index}")
        axis.set_xlabel("Synapse Index")
        axis.set_ylabel("Weight")
        axis.set_xlim(-0.5, neuron_record["synapse_count"] - 0.5)
        axis.set_ylim(0.0, neuron_record["weight_ceiling"] * 1.05)
        axis.grid(alpha=0.3)

    for axis in axes[len(neuron_indices):]:
        axis.set_visible(False)

    figure.suptitle(f"Layer {layer_index + 1}: Final Synaptic Weights", y=1.02)
    figure.tight_layout()
    plt.show()


def plot_layer_faceted_start_vs_final_weights(monitored_records_by_layer, layer_index, max_columns=3):
    neuron_records = monitored_records_by_layer.get(layer_index, {})
    if not neuron_records:
        return

    neuron_indices = sorted(neuron_records.keys())
    figure, axes = _create_facet_axes(len(neuron_indices), max_columns=max_columns)

    for axis, neuron_index in zip(axes, neuron_indices):
        neuron_record = neuron_records[neuron_index]
        if neuron_record["final_synaptic_weights"] is None:
            continue
        initial_weights = np.asarray(neuron_record["initial_synaptic_weights"], dtype=float)
        final_weights = np.asarray(neuron_record["final_synaptic_weights"], dtype=float)
        axis.scatter(initial_weights, final_weights, s=18, alpha=0.8, color="tab:blue")
        diagonal_max = float(neuron_record["weight_ceiling"])
        axis.plot([0.0, diagonal_max], [0.0, diagonal_max], linestyle="--", color="gray", linewidth=1.0)
        axis.set_title(f"Layer {layer_index + 1} Neuron {neuron_index}")
        axis.set_xlabel("Start weight")
        axis.set_ylabel("Final weight")
        axis.set_xlim(0.0, diagonal_max * 1.02)
        axis.set_ylim(0.0, diagonal_max * 1.02)
        axis.grid(alpha=0.3)

    for axis in axes[len(neuron_indices):]:
        axis.set_visible(False)

    figure.suptitle(f"Layer {layer_index + 1}: Start vs Final Weights", y=1.02)
    figure.tight_layout()
    plt.show()


def compute_normalized_cross_correlation(reference_signal, compare_signal, max_lag_samples):
    reference_signal = np.asarray(reference_signal, dtype=float)
    compare_signal = np.asarray(compare_signal, dtype=float)
    max_lag_samples = max(int(max_lag_samples), 1)

    sample_count = min(reference_signal.size, compare_signal.size)
    empty_lags = np.arange(-max_lag_samples, max_lag_samples + 1, dtype=int)
    if sample_count < 2:
        return empty_lags, np.zeros(empty_lags.shape[0], dtype=float)

    reference_signal = reference_signal[:sample_count]
    compare_signal = compare_signal[:sample_count]

    reference_signal = reference_signal - np.mean(reference_signal)
    compare_signal = compare_signal - np.mean(compare_signal)

    reference_std = np.std(reference_signal)
    compare_std = np.std(compare_signal)
    if np.isclose(reference_std, 0.0) or np.isclose(compare_std, 0.0):
        return empty_lags, np.zeros(empty_lags.shape[0], dtype=float)

    normalized_reference = reference_signal / reference_std
    normalized_compare = compare_signal / compare_std

    # Restrict computation to the requested lag window to avoid expensive full-length correlation.
    max_lag_samples = min(max_lag_samples, sample_count - 1)
    lags = np.arange(-max_lag_samples, max_lag_samples + 1, dtype=int)
    correlation = np.zeros(lags.shape[0], dtype=float)

    for lag_index, lag in enumerate(lags):
        if lag < 0:
            reference_window = normalized_reference[:sample_count + lag]
            compare_window = normalized_compare[-lag:]
        elif lag > 0:
            reference_window = normalized_reference[lag:]
            compare_window = normalized_compare[:sample_count - lag]
        else:
            reference_window = normalized_reference
            compare_window = normalized_compare

        if reference_window.size == 0 or compare_window.size == 0:
            correlation[lag_index] = 0.0
        else:
            correlation[lag_index] = float(np.dot(reference_window, compare_window)) / float(sample_count)

    return lags, correlation


def _flatten_neuron_layers(neuron_layers):
    flattened_neurons = []
    for layer_index, neuron_layer in enumerate(neuron_layers):
        for neuron_index, neuron in enumerate(neuron_layer):
            flattened_neurons.append((int(layer_index), int(neuron_index), neuron))
    return flattened_neurons


def _build_spike_count_traces_for_neuron_layers(
    neuron_layers,
    time_step_ms,
    simulation_duration_ms=None,
):
    flattened_neurons = _flatten_neuron_layers(neuron_layers)
    if not flattened_neurons:
        return {
            "spike_count_traces": np.zeros((0, 0), dtype=float),
            "labels": [],
            "run_start_time_ms": 0.0,
            "run_end_time_ms": 0.0,
            "time_step_ms": float(time_step_ms),
        }

    run_end_time_ms = max(float(neuron.elapsed_time_ms) for _, _, neuron in flattened_neurons)
    if simulation_duration_ms is None:
        run_start_time_ms = 0.0
    else:
        run_start_time_ms = max(0.0, run_end_time_ms - float(simulation_duration_ms))

    run_duration_ms = max(run_end_time_ms - run_start_time_ms, float(time_step_ms))
    sample_count = max(int(np.ceil(run_duration_ms / float(time_step_ms))), 1)

    spike_count_traces = np.zeros((len(flattened_neurons), sample_count), dtype=float)
    labels = []

    for flat_index, (layer_index, neuron_index, neuron) in enumerate(flattened_neurons):
        labels.append(
            {
                "layer_index": layer_index,
                "neuron_index": neuron_index,
                "short_label": f"L{layer_index + 1}N{neuron_index}",
                "long_label": f"Layer {layer_index + 1} Neuron {neuron_index}",
            }
        )

        spike_times_ms = np.asarray(getattr(neuron, "postsynaptic_times_ms", np.array([], dtype=float)), dtype=float)
        if spike_times_ms.size == 0:
            continue

        in_window_mask = (spike_times_ms >= run_start_time_ms) & (spike_times_ms <= run_end_time_ms)
        windowed_spike_times = spike_times_ms[in_window_mask]
        if windowed_spike_times.size == 0:
            continue

        relative_spike_times_ms = windowed_spike_times - run_start_time_ms
        bin_indices = np.floor(relative_spike_times_ms / float(time_step_ms)).astype(int)
        bin_indices = np.clip(bin_indices, 0, sample_count - 1)
        np.add.at(spike_count_traces[flat_index], bin_indices, 1.0)

    return {
        "spike_count_traces": spike_count_traces,
        "labels": labels,
        "run_start_time_ms": float(run_start_time_ms),
        "run_end_time_ms": float(run_end_time_ms),
        "time_step_ms": float(time_step_ms),
    }


def compute_pairwise_neuron_cross_correlations(
    neuron_layers,
    time_step_ms,
    max_lag_ms=200.0,
    simulation_duration_ms=None,
    include_autocorrelation=False,
    include_cross_layer_pairs=True,
    target_trace_sample_count=50000,
):
    trace_payload = _build_spike_count_traces_for_neuron_layers(
        neuron_layers,
        time_step_ms,
        simulation_duration_ms=simulation_duration_ms,
    )

    spike_count_traces = trace_payload["spike_count_traces"]
    labels = trace_payload["labels"]
    neuron_count = spike_count_traces.shape[0]

    effective_time_step_ms = float(time_step_ms)
    sample_count = spike_count_traces.shape[1]
    bin_factor = 1
    if target_trace_sample_count is not None and sample_count > int(target_trace_sample_count):
        bin_factor = int(np.ceil(sample_count / float(target_trace_sample_count)))
        full_bins = sample_count // bin_factor
        if full_bins > 0:
            usable_samples = full_bins * bin_factor
            rebinned_traces = spike_count_traces[:, :usable_samples].reshape(neuron_count, full_bins, bin_factor).sum(axis=2)
            if usable_samples < sample_count:
                trailing_bin = spike_count_traces[:, usable_samples:].sum(axis=1, keepdims=True)
                spike_count_traces = np.concatenate([rebinned_traces, trailing_bin], axis=1)
            else:
                spike_count_traces = rebinned_traces
            effective_time_step_ms *= float(bin_factor)

    max_lag_samples = max(int(round(float(max_lag_ms) / effective_time_step_ms)), 1)
    lags_samples = np.arange(-max_lag_samples, max_lag_samples + 1, dtype=int)
    correlations = np.full((neuron_count, neuron_count, lags_samples.size), np.nan, dtype=float)

    for source_index in range(neuron_count):
        for target_index in range(neuron_count):
            if not include_autocorrelation and source_index == target_index:
                continue

            if not include_cross_layer_pairs:
                source_layer = labels[source_index]["layer_index"]
                target_layer = labels[target_index]["layer_index"]
                if source_layer != target_layer:
                    continue

            pair_lags_samples, pair_correlation = compute_normalized_cross_correlation(
                spike_count_traces[source_index],
                spike_count_traces[target_index],
                max_lag_samples=max_lag_samples,
            )

            if pair_lags_samples.size != lags_samples.size:
                remapped = np.full(lags_samples.shape[0], np.nan, dtype=float)
                lag_to_index = {int(lag): idx for idx, lag in enumerate(lags_samples)}
                for lag_value, corr_value in zip(pair_lags_samples, pair_correlation):
                    mapped_index = lag_to_index.get(int(lag_value))
                    if mapped_index is not None:
                        remapped[mapped_index] = float(corr_value)
                correlations[source_index, target_index, :] = remapped
            else:
                correlations[source_index, target_index, :] = pair_correlation

    return {
        "lags_samples": lags_samples,
        "lags_ms": lags_samples.astype(float) * effective_time_step_ms,
        "correlations": correlations,
        "labels": labels,
        "spike_count_traces": spike_count_traces,
        "run_start_time_ms": trace_payload["run_start_time_ms"],
        "run_end_time_ms": trace_payload["run_end_time_ms"],
        "time_step_ms": trace_payload["time_step_ms"],
        "correlation_time_step_ms": effective_time_step_ms,
        "bin_factor": int(bin_factor),
    }


def plot_pairwise_neuron_cross_correlations(
    neuron_layers,
    time_step_ms,
    max_lag_ms=200.0,
    simulation_duration_ms=None,
    include_autocorrelation=False,
    include_cross_layer_pairs=True,
    target_trace_sample_count=50000,
    figsize_per_axis=(2.2, 1.9),
):
    pairwise_result = compute_pairwise_neuron_cross_correlations(
        neuron_layers=neuron_layers,
        time_step_ms=time_step_ms,
        max_lag_ms=max_lag_ms,
        simulation_duration_ms=simulation_duration_ms,
        include_autocorrelation=include_autocorrelation,
        include_cross_layer_pairs=include_cross_layer_pairs,
        target_trace_sample_count=target_trace_sample_count,
    )

    labels = pairwise_result["labels"]
    neuron_count = len(labels)
    if neuron_count == 0:
        return pairwise_result

    lags_ms = pairwise_result["lags_ms"]
    correlations = pairwise_result["correlations"]
    figure, axes = plt.subplots(
        neuron_count,
        neuron_count,
        figsize=(figsize_per_axis[0] * neuron_count, figsize_per_axis[1] * neuron_count),
        squeeze=False,
        sharex=True,
        sharey=True,
    )

    for source_index in range(neuron_count):
        for target_index in range(neuron_count):
            axis = axes[source_index, target_index]
            pair_correlation = correlations[source_index, target_index, :]

            if np.all(np.isnan(pair_correlation)):
                axis.set_axis_off()
                continue

            axis.plot(lags_ms, pair_correlation, color="tab:blue", linewidth=0.9)
            axis.axhline(0.0, color="gray", linestyle="--", linewidth=0.6)
            axis.axvline(0.0, color="gray", linestyle=":", linewidth=0.6)
            axis.grid(alpha=0.25)

            if source_index == neuron_count - 1:
                axis.set_xlabel("Lag (ms)", fontsize=7)
            else:
                axis.tick_params(axis="x", labelbottom=False)

            if target_index == 0:
                axis.set_ylabel(labels[source_index]["short_label"], fontsize=7)
            else:
                axis.tick_params(axis="y", labelleft=False)

            if source_index == 0:
                axis.set_title(labels[target_index]["short_label"], fontsize=7)

    bin_factor = int(pairwise_result.get("bin_factor", 1))
    correlation_time_step_ms = float(pairwise_result.get("correlation_time_step_ms", time_step_ms))
    if bin_factor > 1:
        title = (
            "Pairwise Neuron Cross-Correlations "
            f"(binned x{bin_factor}, dt={correlation_time_step_ms:.3g} ms)"
        )
    else:
        title = "Pairwise Neuron Cross-Correlations"

    figure.suptitle(title, y=1.01)
    figure.tight_layout()
    plt.show()

    return pairwise_result

