import argparse
import json
from pathlib import Path

import numpy as np


class Input:
    def __init__(self, num_outputs, time_step_ms, average_redraw_duration_ms, stimulated_spike_rate_hz=40.0):
        self.num_outputs = num_outputs
        self.time_step_ms = time_step_ms
        self.average_redraw_duration_ms = average_redraw_duration_ms
        self.stimulated_spike_rate_hz = stimulated_spike_rate_hz

        self.current_index = 0
        self.current_input = np.zeros(self.num_outputs, dtype=float)
        self.current_spike_events = np.zeros(self.num_outputs, dtype=bool)
        self.elapsed_time_ms = 0.0
        self.current_redraw_duration_ms = 0.0

    def generate_next_activity(self):
        if self.current_redraw_duration_ms <= 0.0:
            self.current_redraw_duration_ms = np.random.exponential(self.average_redraw_duration_ms)
            self.current_index = np.random.randint(0, self.num_outputs)

            # Circular Gaussian profile centered at current_index with wrap-around at array edges.
            indices = np.arange(self.num_outputs, dtype=float)
            sigma = max(self.num_outputs / 25.0, 1e-12)
            linear_distance = np.abs(indices - float(self.current_index))
            circular_distance = np.minimum(linear_distance, self.num_outputs - linear_distance)
            z_scores = circular_distance / sigma
            self.current_input = np.exp(-0.5 * z_scores ** 2) / np.sqrt(2.0 * np.pi)

        # Convert stimulated_spike_rate_hz to per-step probability at the maximally stimulated index.
        peak_spike_probability = 1 - np.exp(-self.stimulated_spike_rate_hz * (self.time_step_ms / 1000.0))
        peak_input_value = max(float(self.current_input[self.current_index]), 1e-12)
        spike_probabilities = peak_spike_probability * (self.current_input / peak_input_value)
        spike_probabilities = np.clip(spike_probabilities, 0.0, 1.0)
        self.current_spike_events = np.random.rand(self.num_outputs) < spike_probabilities

        self.current_redraw_duration_ms -= self.time_step_ms
        self.elapsed_time_ms += self.time_step_ms
        return self.current_spike_events.copy()

# Multi-layer simulation
from neuron_simulation_utils import (
    TraceConfig,
    Neuron,
    select_monitored_neurons,
    run_multilayer_simulation_with_recording,
)

_input_count = 100
_time_step_ms = 1.0

base_neuron_arguments = dict(
    ltp_trace_tau=20.0,
    ltd_trace_tau=20.0,
    ltp_step_size=0.015 * 20,
    ltd_step_size_ratio = 1.0,
    weight_ceiling=6 / np.sqrt(_input_count),  # Scale weight ceiling with input count to maintain manageable total synaptic strength
    excitatory_decay_tau=5.0,
    resting_voltage=-74.0,
    reset_voltage=-80.0,
    excitatory_reversal_voltage=0.0,
    membrane_tau=10.0,
    spike_threshold=-55.0,
    noise_multiplier=0.8 * np.sqrt(2),
    synaptic_weight_decay_tau=2_000_000.0,
    target_firing_rate_hz=7.0,
    homeostatic_plasticity_step_size=2e-6,
    homeostatic_plasticity_firing_rate_integration_tau=5000,
)

# As we'll be passing presynaptic_spike_events to the neurons, this doesn't matter (except time_step_ms)
layer_sizes = [10, 3] #, 10]
configure_inputs_arguments = dict(
    base_presynaptic_cortical_firing_rate_per_ms=7.0,
    shared_noise_ratio=0.5,
    input_group_labels=[1] * (_input_count),
    average_correlation_time_ms=20.0,
    group_correlation_flags=[False],
    time_step_ms=_time_step_ms,
 )

def seed_layer_synaptic_weights_with_circular_peaks(neuron_layer, peak_spread_fraction=0.04):
    if len(neuron_layer) == 0:
        return

    input_count = int(neuron_layer[0].synapse_count)
    neuron_count = len(neuron_layer)
    indices = np.arange(input_count, dtype=float)
    sigma = max(input_count * peak_spread_fraction, 1.0)

    for neuron_index, neuron in enumerate(neuron_layer):
        peak_index = int(round(neuron_index * input_count / max(neuron_count, 1))) % input_count
        linear_distance = np.abs(indices - float(peak_index))
        circular_distance = np.minimum(linear_distance, input_count - linear_distance)
        profile = np.exp(-0.5 * (circular_distance / sigma) ** 2)
        profile = profile / max(float(np.max(profile)), 1e-12)
        neuron.synaptic_weights = np.clip(
            float(neuron.weight_ceiling) * profile,
            0.0,
            float(neuron.weight_ceiling),
        )

layer_1_neurons = [
    Neuron(input_count=_input_count, **base_neuron_arguments)
    for _ in range(layer_sizes[0])
]
seed_layer_synaptic_weights_with_circular_peaks(layer_1_neurons)
for index, neuron in enumerate(layer_1_neurons):
    neuron.configure_inputs(**configure_inputs_arguments)


layer_2_input_count = layer_sizes[0]
base_neuron_arguments["weight_ceiling"] *= 1
base_neuron_arguments["homeostatic_plasticity_step_size"] *= 0.5
base_neuron_arguments["target_firing_rate_hz"] *= 0.25
layer_2_neurons = [
    Neuron(input_count=layer_2_input_count, **base_neuron_arguments)
    for _ in range(layer_sizes[1])
]
seed_layer_synaptic_weights_with_circular_peaks(layer_2_neurons)
configure_inputs_arguments['input_group_labels'] = [1] * layer_2_input_count
for neuron in layer_2_neurons:
    neuron.configure_inputs(**configure_inputs_arguments)

# layer_3_input_count = layer_sizes[1]
# layer_3_neurons = [
#     Neuron(input_count=layer_3_input_count, **base_neuron_arguments)
#     for _ in range(layer_sizes[2])
# ]
# seed_layer_synaptic_weights_with_circular_peaks(layer_3_neurons)
# configure_inputs_arguments['input_group_labels'] = [1] * layer_3_input_count
# for neuron in layer_3_neurons:
#     neuron.configure_inputs(**configure_inputs_arguments)

neuron_layers = [layer_1_neurons, layer_2_neurons] #, layer_3_neurons]

parser = argparse.ArgumentParser(description="Run the multi-layer neuron simulation.")
parser.add_argument("--duration-ms", type=float, default=2000000.0)
simulation_duration_ms = parser.parse_args().duration_ms

# Multi-layer monitor/plot settings
multilayer_sample_count = 3
multilayer_sampling_seed = 42
multilayer_window_duration_ms = 1000.0
multilayer_max_columns = 3

multilayer_show_live_voltage_plot = False
multilayer_live_voltage_plot_update_interval_ms = 500.0

multilayer_show_live_synaptic_weights_plot = True
multilayer_live_plot_update_interval_ms = 500.0

multilayer_show_final_voltage_plot = True
multilayer_show_windowed_voltage_plot = True
multilayer_show_final_synaptic_weights_plot = True
multilayer_show_start_vs_final_synaptic_weights_plot = True
multilayer_show_pairwise_cross_correlation_plot = True
multilayer_cross_correlation_max_lag_ms = 200.0
multilayer_include_autocorrelation = False
multilayer_include_cross_layer_pairs = True

# Simulation loop for multi-layer network using shared recorder/plot helpers
multilayer_input_generator = Input(
    _input_count,
    _time_step_ms,
    average_redraw_duration_ms=20.0,
    stimulated_spike_rate_hz=40.0,
)

monitored_neurons_by_layer = select_monitored_neurons(
    layer_sizes,
    sample_count=multilayer_sample_count,
    seed=multilayer_sampling_seed,
)

multilayer_trace_config = TraceConfig(
    simulation_duration_ms=simulation_duration_ms,
    stats_window_duration_ms=5000.0,
    window_duration_ms=multilayer_window_duration_ms,
    record_presynaptic_event_lines=False,
    record_postsynaptic_spike_lines=True,
    record_shared_noise_trace=True,
)

# Run simulation

multilayer_results = run_multilayer_simulation_with_recording(
    neuron_layers=neuron_layers,
    input_generator=multilayer_input_generator,
    time_step_ms=_time_step_ms,
    trace_config=multilayer_trace_config,
    monitored_neurons_by_layer=monitored_neurons_by_layer,
    print_times=False,
    show_live_voltage_plot=multilayer_show_live_voltage_plot,
    live_voltage_plot_update_interval_ms=multilayer_live_voltage_plot_update_interval_ms,
    live_voltage_plot_max_columns=multilayer_max_columns,
    show_live_synaptic_weights_plot=multilayer_show_live_synaptic_weights_plot,
    live_weight_plot_update_interval_ms=multilayer_live_plot_update_interval_ms,
    live_weight_plot_max_columns=multilayer_max_columns,
)

multilayer_monitored_records_by_layer = multilayer_results["monitored_records_by_layer"]
multilayer_layer_spike_counts = multilayer_results["layer_spike_counts"]

output_path = Path(__file__).resolve().parent / "experiment_outputs" / "multi_layer_run.npz"
output_path.parent.mkdir(parents=True, exist_ok=True)
result_arrays = {}
record_metadata = {}
for layer_index, neuron_records in multilayer_monitored_records_by_layer.items():
    record_metadata[str(layer_index)] = {}
    for neuron_index, neuron_record in neuron_records.items():
        serialized_record = {"arrays": {}, "values": {}}
        for field, value in neuron_record.items():
            if isinstance(value, np.ndarray):
                array_key = f"record_{layer_index}_{neuron_index}_{field}"
                result_arrays[array_key] = value
                serialized_record["arrays"][field] = array_key
            elif isinstance(value, np.generic):
                serialized_record["values"][field] = value.item()
            else:
                serialized_record["values"][field] = value
        record_metadata[str(layer_index)][str(neuron_index)] = serialized_record

neuron_spike_array_keys = {}
for layer_index, neuron_layer in enumerate(neuron_layers):
    neuron_spike_array_keys[str(layer_index)] = {}
    for neuron_index, neuron in enumerate(neuron_layer):
        array_key = f"spikes_{layer_index}_{neuron_index}"
        result_arrays[array_key] = np.asarray(neuron.postsynaptic_times_ms, dtype=float)
        neuron_spike_array_keys[str(layer_index)][str(neuron_index)] = array_key

run_metadata = {
    "simulation_duration_ms": float(multilayer_results["simulation_duration_ms"]),
    "time_step_ms": float(_time_step_ms),
    "layer_sizes": layer_sizes,
    "record_metadata": record_metadata,
    "neuron_spike_array_keys": neuron_spike_array_keys,
    "monitored_neurons_by_layer": {
        str(layer_index): np.asarray(indices, dtype=int).tolist()
        for layer_index, indices in monitored_neurons_by_layer.items()
    },
    "layer_spike_counts": {
        str(layer_index): int(count)
        for layer_index, count in multilayer_layer_spike_counts.items()
    },
    "show_shared_noise_line": True,
    "multilayer_window_duration_ms": multilayer_window_duration_ms,
    "multilayer_max_columns": multilayer_max_columns,
    "multilayer_show_final_voltage_plot": multilayer_show_final_voltage_plot,
    "multilayer_show_windowed_voltage_plot": multilayer_show_windowed_voltage_plot,
    "multilayer_show_final_synaptic_weights_plot": multilayer_show_final_synaptic_weights_plot,
    "multilayer_show_start_vs_final_synaptic_weights_plot": multilayer_show_start_vs_final_synaptic_weights_plot,
    "multilayer_show_pairwise_cross_correlation_plot": multilayer_show_pairwise_cross_correlation_plot,
    "multilayer_cross_correlation_max_lag_ms": multilayer_cross_correlation_max_lag_ms,
    "multilayer_include_autocorrelation": multilayer_include_autocorrelation,
    "multilayer_include_cross_layer_pairs": multilayer_include_cross_layer_pairs,
}
np.savez_compressed(
    output_path,
    metadata=np.asarray(json.dumps(run_metadata)),
    **result_arrays,
)
print(f"Saved simulation data to {output_path}")
