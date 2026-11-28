import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from plotting_statistics_utils import (
    plot_layer_faceted_final_voltage,
    plot_layer_faceted_windowed_voltage,
    plot_layer_faceted_final_weights,
    plot_layer_faceted_start_vs_final_weights,
    plot_pairwise_neuron_cross_correlations,
)

data_path = Path(__file__).resolve().parent / "experiment_outputs" / "multi_layer_run.npz"
with np.load(data_path, allow_pickle=False) as simulation_data:
    run_metadata = json.loads(str(simulation_data["metadata"]))
    multilayer_monitored_records_by_layer = {}
    for layer_index, neuron_records in run_metadata["record_metadata"].items():
        multilayer_monitored_records_by_layer[int(layer_index)] = {}
        for neuron_index, serialized_record in neuron_records.items():
            record = serialized_record["values"]
            record.update({
                field: simulation_data[array_key].copy()
                for field, array_key in serialized_record["arrays"].items()
            })
            multilayer_monitored_records_by_layer[int(layer_index)][int(neuron_index)] = record

    monitored_neurons_by_layer = {
        int(layer_index): np.asarray(indices, dtype=int)
        for layer_index, indices in run_metadata["monitored_neurons_by_layer"].items()
    }
    multilayer_layer_spike_counts = {
        int(layer_index): count
        for layer_index, count in run_metadata["layer_spike_counts"].items()
    }
    neuron_layers = [
        [
            SimpleNamespace(
                elapsed_time_ms=run_metadata["simulation_duration_ms"],
                postsynaptic_times_ms=simulation_data[
                    run_metadata["neuron_spike_array_keys"][str(layer_index)][str(neuron_index)]
                ].copy(),
            )
            for neuron_index in range(layer_size)
        ]
        for layer_index, layer_size in enumerate(run_metadata["layer_sizes"])
    ]

multilayer_show_final_voltage_plot = run_metadata["multilayer_show_final_voltage_plot"]
multilayer_show_windowed_voltage_plot = run_metadata["multilayer_show_windowed_voltage_plot"]
multilayer_show_final_synaptic_weights_plot = run_metadata["multilayer_show_final_synaptic_weights_plot"]
multilayer_show_start_vs_final_synaptic_weights_plot = run_metadata["multilayer_show_start_vs_final_synaptic_weights_plot"]
multilayer_show_pairwise_cross_correlation_plot = run_metadata["multilayer_show_pairwise_cross_correlation_plot"]
multilayer_window_duration_ms = run_metadata["multilayer_window_duration_ms"]
multilayer_max_columns = run_metadata["multilayer_max_columns"]
multilayer_cross_correlation_max_lag_ms = run_metadata["multilayer_cross_correlation_max_lag_ms"]
multilayer_include_autocorrelation = run_metadata["multilayer_include_autocorrelation"]
multilayer_include_cross_layer_pairs = run_metadata["multilayer_include_cross_layer_pairs"]
_time_step_ms = run_metadata["time_step_ms"]


print("Multi-layer run complete.")
for layer_index in range(len(neuron_layers)):
    sampled_indices = monitored_neurons_by_layer.get(layer_index, np.array([], dtype=int))
    print(
        f"Layer {layer_index + 1}: monitored neurons {sampled_indices.tolist()} | total spikes {multilayer_layer_spike_counts[layer_index]}"
    )

    if multilayer_show_final_voltage_plot:
        plot_layer_faceted_final_voltage(
            multilayer_monitored_records_by_layer,
            layer_index=layer_index,
            show_shared_noise_line=run_metadata["show_shared_noise_line"],
            max_columns=multilayer_max_columns,
        )

    if multilayer_show_windowed_voltage_plot:
        plot_layer_faceted_windowed_voltage(
            multilayer_monitored_records_by_layer,
            layer_index=layer_index,
            window_duration_ms=multilayer_window_duration_ms,
            max_columns=multilayer_max_columns,
        )

    if multilayer_show_final_synaptic_weights_plot:
        plot_layer_faceted_final_weights(
            multilayer_monitored_records_by_layer,
            layer_index=layer_index,
            max_columns=multilayer_max_columns,
        )

    if multilayer_show_start_vs_final_synaptic_weights_plot:
        plot_layer_faceted_start_vs_final_weights(
            multilayer_monitored_records_by_layer,
            layer_index=layer_index,
            max_columns=multilayer_max_columns,
        )

if multilayer_show_pairwise_cross_correlation_plot:
    plot_pairwise_neuron_cross_correlations(
        neuron_layers=neuron_layers,
        time_step_ms=_time_step_ms,
        max_lag_ms=multilayer_cross_correlation_max_lag_ms,
        simulation_duration_ms=run_metadata["simulation_duration_ms"],
        include_autocorrelation=multilayer_include_autocorrelation,
        include_cross_layer_pairs=multilayer_include_cross_layer_pairs,
    )
