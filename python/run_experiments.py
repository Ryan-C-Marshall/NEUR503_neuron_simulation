# Author: Ryan Marshall
# Student ID: 261139152


###############
### IMPORTS ###
###############
import argparse
import json
from pathlib import Path

import numpy as np
from neuron_simulation_utils import Neuron
import neuron_simulation_utils
import plotting_statistics_utils

#########################
### INITIALIZE NEURON ###
#########################

# Initialize a Neuron and configure run parameters.

REFERENCE_SYNAPSE_COUNT = 50
_input_count = 100

# Types of neurons
no_oscillation_neuron = Neuron(
    input_count=_input_count,
    ltp_trace_tau=20.0,
    ltd_trace_tau=20.0,
    ltp_step_size=0.0015 * 3,
    ltd_step_size_ratio = 1.05,
    weight_ceiling=2,
    excitatory_decay_tau=5.0,
    resting_voltage=-74.0,
    reset_voltage=-80.0,
    excitatory_reversal_voltage=0.0,
    membrane_tau=10.0,
    spike_threshold=-55.0,
    noise_multiplier=0.3 * np.sqrt(2),
    synaptic_weight_decay_tau=3_000_000.0,
    target_firing_rate_hz=7.0,
    homeostatic_plasticity_step_size=1e-8 * 10,
    homeostatic_plasticity_firing_rate_integration_tau=5000,
)

fast_learning_neuron = Neuron(
    input_count=_input_count,
    ltp_trace_tau=20.0,
    ltd_trace_tau=20.0,
    ltp_step_size=0.0015 * 10,
    ltd_step_size_ratio = 1.05,
    weight_ceiling=2,
    excitatory_decay_tau=5.0,
    resting_voltage=-74.0,
    reset_voltage=-80.0,
    excitatory_reversal_voltage=0.0,
    membrane_tau=10.0,
    spike_threshold=-55.0,
    noise_multiplier=0.3 * np.sqrt(2),
    synaptic_weight_decay_tau=3_000_000.0,
    target_firing_rate_hz=7.0,
    homeostatic_plasticity_step_size=1e-8 * 10,
    homeostatic_plasticity_firing_rate_integration_tau=5000,
)

# This neuron implements custom weight delta rules that make it easier for low-weighted synapses
# to increase their weights, and harder for high-weighted synapses to increase their weights.
dynamic_weight_delta_neuron = Neuron(
    input_count=_input_count,
    ltp_trace_tau=20.0,
    ltd_trace_tau=20.0,
    ltp_step_size=0.0015 * 8, # 25 # _input_count / 4,
    ltd_step_size_ratio = 2.1,
    weight_ceiling=1,
    excitatory_decay_tau=5.0,
    resting_voltage=-74.0,
    reset_voltage=-80.0,
    excitatory_reversal_voltage=0.0,
    membrane_tau=10.0,
    spike_threshold=-55.0,
    noise_multiplier=0.3 * np.sqrt(2),
    synaptic_weight_decay_tau=3_000_000.0,
    target_firing_rate_hz=7.0,
    initial_mean_drive=0.25,
    homeostatic_plasticity_step_size=1e-7,
    homeostatic_plasticity_firing_rate_integration_tau=5000
)

from collections.abc import Callable

# LTP / LTD constants
target_proportion_of_potentiated_synapses = 0.4

# k0. Higher k0 means faster decay of potentiated synapses.
# Too high, and all synapses get depressed too far.
# Too low, and individual synapses can saturate regardless of group.
LTP_DECAY_CONSTANT = 3.2
# At N = 100 and 0.25 correlated proportion:
#   4.2: Works reasonably well.
#   4.1: About 1/3 of the correlated are potentiated. The rest are depressed.
#   5.5: A little too high.
#   5.3: Works quite well.
# At N = 100 and 0.4 correlated proportion:
#   4: Works reasonably well. Could probably go even lower.
#   3.2: Works well. Wouldn't go lower.
# At N = 200 and 0.25 correlated proportion:
#   5.2: Doesn't work at 200 inputs (0.25 proportion)
#   4.8: Works okay but not great at 200 (0.25) -- the uncorrelated group fails to depress while only some correlated neurons potentiate.
#   3.5: Works great at N = 200 (0.25)




k0 = LTP_DECAY_CONSTANT
synapse_ratio = _input_count / REFERENCE_SYNAPSE_COUNT
k = weight_determined_decay_constant = k0 * synapse_ratio * target_proportion_of_potentiated_synapses

LTP_PREFACTOR_CONSTANT = 2

# LTP / LTD rule logic:
def make_scaling_postsynaptic_weight_delta_rule(neuron):
    prefactor = LTP_PREFACTOR_CONSTANT / synapse_ratio     # scales with 1/N
    def rule(postsynaptic_spike_flag: bool) -> np.ndarray:
        if not postsynaptic_spike_flag:
            return np.zeros(neuron.synapse_count)            # (this branch never runs anyway)
        return neuron.ltp_step_size * neuron.presynaptic_trace * \
            np.exp(-weight_determined_decay_constant * neuron.synaptic_weights) * prefactor
    return rule

def make_scaling_presynaptic_weight_delta_rule(neuron):
    def rule(presynaptic_spike_flags: np.ndarray) -> np.ndarray:
        neuron._presynaptic_weight_delta.fill(0.0)
        neuron._presynaptic_weight_delta[presynaptic_spike_flags] = -(
            neuron.ltd_step_size() * neuron.postsynaptic_trace / synapse_ratio # scales with 1/N
        )
        return neuron._presynaptic_weight_delta

    return rule

dynamic_weight_delta_neuron.set_weight_delta_rules(
    presynaptic_weight_delta_rule=make_scaling_presynaptic_weight_delta_rule(dynamic_weight_delta_neuron),
    postsynaptic_weight_delta_rule=make_scaling_postsynaptic_weight_delta_rule(dynamic_weight_delta_neuron)
)

neuron = dynamic_weight_delta_neuron

proportion = target_proportion_of_potentiated_synapses
neuron.configure_inputs(
    base_presynaptic_cortical_firing_rate_per_ms=7.0,
    shared_noise_ratio=0.5,
    input_group_labels=[1] * int(_input_count * proportion) + [2] * (_input_count - int(_input_count * proportion)),
    average_correlation_time_ms=20.0,
    group_correlation_flags=[True, False],
    time_step_ms=1.0,
)

parser = argparse.ArgumentParser(description="Run the single-neuron experiment.")
parser.add_argument("--duration-ms", type=float, default=25_000_000)
simulation_duration_ms = parser.parse_args().duration_ms

# How often to refresh live figures.
plot_update_interval_ms = 5000

# Plot toggles.
stats_window_duration_ms = 5000
show_live_voltage_plot = False
show_final_voltage_plot = False
show_live_synaptic_weights_plot = True
show_final_synaptic_weights_plot = True
show_start_vs_final_synaptic_weights_plot = True
show_postsynaptic_noise_cross_correlation_plot = True
cross_correlation_window_ms = 15000
cross_correlation_plot_window_ms = 500
show_windowed_voltage_plot = True
voltage_plot_window_ms = 1000
show_shared_noise_line = True
print_times = True

# Event overlay toggles for voltage plots.
show_presynaptic_event_lines = False
show_postsynaptic_spike_lines = True

##########################
### PREPARE SIMULATION ###
##########################

window_duration_ms = 2000.0

needs_presynaptic_event_data = show_presynaptic_event_lines and (
    show_live_voltage_plot or show_final_voltage_plot or show_windowed_voltage_plot
)
needs_postsynaptic_event_data = show_postsynaptic_spike_lines and (
    show_live_voltage_plot or show_final_voltage_plot or show_windowed_voltage_plot
)

voltage_time_ms = []
membrane_voltage_trace = []
correlated_group_noise_trace = []
postsynaptic_spike_times_ms = np.array([], dtype=float)
presynaptic_event_times_ms = []
presynaptic_event_total_weights = []

# Per-timestep event traces for run-window statistics.
relative_time_trace_ms = []
presynaptic_event_count_trace = []
postsynaptic_event_count_trace = []

run_start_time_ms = neuron.elapsed_time_ms
initial_synaptic_weights = neuron.synaptic_weights.copy()
total_presynaptic_event_count = 0
total_postsynaptic_event_count = 0

voltage_lower_bound = min(neuron.resting_voltage, neuron.reset_voltage) - 2
voltage_upper_bound = neuron.excitatory_reversal_voltage + 2
synapse_indices = np.arange(neuron.synapse_count)


def elapsed_run_time_ms():
    return neuron.elapsed_time_ms - run_start_time_ms


def should_refresh_live_outputs():
    elapsed_ms = elapsed_run_time_ms()
    return (elapsed_ms % plot_update_interval_ms) < neuron.time_step_ms or elapsed_ms >= simulation_duration_ms


###########################
### RUN SIMULATION LOOP ###
###########################

# -----------------------------
# Optional live voltage figure
# -----------------------------
live_voltage_plot = None

if show_live_voltage_plot:
    live_voltage_plot = plotting_statistics_utils._initialize_live_voltage_plot(
        voltage_lower_bound=voltage_lower_bound,
        voltage_upper_bound=voltage_upper_bound,
        needs_presynaptic_event_data=needs_presynaptic_event_data,
    )

# -----------------------------
# Optional live synaptic-weight figure
# -----------------------------

single_neuron_layer = [[neuron]]
single_neuron_monitored_indices = {0: np.array([0], dtype=int)}
live_weight_plot_handles_by_layer = None

if show_live_synaptic_weights_plot:
    live_weight_plot_handles_by_layer = plotting_statistics_utils._initialize_live_weight_plot_handles(
        neuron_layers=single_neuron_layer,
        monitored_neurons_by_layer=single_neuron_monitored_indices,
        max_columns=1,
    )

while elapsed_run_time_ms() < simulation_duration_ms:
    simulation_data = neuron.tick(copy_results=False, include_postsynaptic_history=False)

    current_time_ms = neuron.elapsed_time_ms
    current_weights = simulation_data["synaptic_weights"]
    current_presynaptic_event_count = int(np.count_nonzero(simulation_data["presynaptic_spike_events"]))
    current_postsynaptic_event_count = int(simulation_data["postsynaptic_spike"])

    total_presynaptic_event_count += current_presynaptic_event_count
    total_postsynaptic_event_count += current_postsynaptic_event_count

    current_relative_time_ms = current_time_ms - run_start_time_ms
    relative_time_trace_ms.append(current_relative_time_ms)
    presynaptic_event_count_trace.append(current_presynaptic_event_count)
    postsynaptic_event_count_trace.append(current_postsynaptic_event_count)

    voltage_time_ms.append(current_time_ms)
    membrane_voltage_trace.append(simulation_data["membrane_voltage"])
    correlated_group_noise_trace.append(simulation_data["correlated_group_noise"])

    if needs_presynaptic_event_data and current_presynaptic_event_count > 0:
        presynaptic_event_times_ms.append(current_time_ms)
        active_synaptic_weights = current_weights[simulation_data["presynaptic_spike_events"]]
        presynaptic_event_total_weights.append(float(np.sum(active_synaptic_weights)))

    if needs_postsynaptic_event_data:
        postsynaptic_spike_times_ms = simulation_data["postsynaptic_spike_events"]

    if should_refresh_live_outputs():
        if print_times:
            print(f"\rTime: {elapsed_run_time_ms():.1f} ms / {simulation_duration_ms:.1f} ms", end="")

        if show_live_voltage_plot:
            plotting_statistics_utils._update_live_voltage_plot(
                live_voltage_plot=live_voltage_plot,
                voltage_time_ms=voltage_time_ms,
                membrane_voltage_trace=membrane_voltage_trace,
                current_time_ms=current_time_ms,
                presynaptic_event_times_ms=presynaptic_event_times_ms,
                presynaptic_event_total_weights=presynaptic_event_total_weights,
                postsynaptic_spike_times_ms=postsynaptic_spike_times_ms,
                needs_presynaptic_event_data=needs_presynaptic_event_data,
                needs_postsynaptic_event_data=needs_postsynaptic_event_data,
            )

        if show_live_synaptic_weights_plot and live_weight_plot_handles_by_layer:
            plotting_statistics_utils._update_live_weight_plot_handles(
                neuron_layers=single_neuron_layer,
                live_weight_plot_handles_by_layer=live_weight_plot_handles_by_layer,
            )

# Get one last set of results after the simulation loop ends, so we have the final synaptic weights and postsynaptic spike history.
simulation_data = neuron.tick(copy_results=True, include_postsynaptic_history=True)


run_duration_ms = max(elapsed_run_time_ms(), 1e-12)
relative_time_trace_ms = np.asarray(relative_time_trace_ms)
presynaptic_event_count_trace = np.asarray(presynaptic_event_count_trace)
postsynaptic_event_count_trace = np.asarray(postsynaptic_event_count_trace)

first_stats_mask = relative_time_trace_ms <= stats_window_duration_ms
last_stats_mask = relative_time_trace_ms >= (run_duration_ms - stats_window_duration_ms)

first_window_actual_duration_ms = max(np.sum(first_stats_mask) * neuron.time_step_ms, 1e-12)
last_window_actual_duration_ms = max(np.sum(last_stats_mask) * neuron.time_step_ms, 1e-12)

first_window_avg_presynaptic_events_per_ms = float(np.sum(presynaptic_event_count_trace[first_stats_mask]) / first_window_actual_duration_ms)
first_window_avg_postsynaptic_events_per_ms = float(np.sum(postsynaptic_event_count_trace[first_stats_mask]) / first_window_actual_duration_ms)
last_window_avg_presynaptic_events_per_ms = float(np.sum(presynaptic_event_count_trace[last_stats_mask]) / last_window_actual_duration_ms)
last_window_avg_postsynaptic_events_per_ms = float(np.sum(postsynaptic_event_count_trace[last_stats_mask]) / last_window_actual_duration_ms)

group_1_mask = neuron.input_group_labels == 1
group_2_mask = neuron.input_group_labels == 2
final_average_group_1_synaptic_weight = float(np.mean(neuron.synaptic_weights[group_1_mask])) if np.any(group_1_mask) else float("nan")
final_average_group_2_synaptic_weight = float(np.mean(neuron.synaptic_weights[group_2_mask])) if np.any(group_2_mask) else float("nan")

run_statistics = {
    "Average presynaptic events per ms": total_presynaptic_event_count / run_duration_ms,
    "Average postsynaptic events per ms": total_postsynaptic_event_count / run_duration_ms,
    "Number of postsynaptic events over the entire run": total_postsynaptic_event_count,
    f"Average presynaptic events per ms (first {stats_window_duration_ms:.1f} ms)": first_window_avg_presynaptic_events_per_ms,
    f"Average postsynaptic events per ms (first {stats_window_duration_ms:.1f} ms)": first_window_avg_postsynaptic_events_per_ms,
    f"Average presynaptic events per ms (last {stats_window_duration_ms:.1f} ms)": last_window_avg_presynaptic_events_per_ms,
    f"Average postsynaptic events per ms (last {stats_window_duration_ms:.1f} ms)": last_window_avg_postsynaptic_events_per_ms,
    "Final average group 1 synaptic weight": final_average_group_1_synaptic_weight,
    "Final average group 2 synaptic weight": final_average_group_2_synaptic_weight,
}

if print_times:
    print()

print("Run statistics:")
for statistic_name, statistic_value in run_statistics.items():
    if isinstance(statistic_value, float):
        print(f"{statistic_name}: {statistic_value:.6f}")
    else:
        print(f"{statistic_name}: {statistic_value}")

# Close live figures so final figures are clean.
if show_live_voltage_plot:
    plotting_statistics_utils._close_live_voltage_plot(live_voltage_plot)
if show_live_synaptic_weights_plot and live_weight_plot_handles_by_layer:
    plotting_statistics_utils._close_live_weight_plot_handles(live_weight_plot_handles_by_layer)

output_path = Path(__file__).resolve().parent / "experiment_outputs" / "experiment_run.npz"
output_path.parent.mkdir(parents=True, exist_ok=True)
run_metadata = {
    "run_start_time_ms": float(run_start_time_ms),
    "run_duration_ms": float(run_duration_ms),
    "voltage_lower_bound": float(voltage_lower_bound),
    "voltage_upper_bound": float(voltage_upper_bound),
    "weight_ceiling": float(neuron.weight_ceiling),
    "synapse_count": int(neuron.synapse_count),
    "time_step_ms": float(neuron.time_step_ms),
    "show_final_voltage_plot": bool(show_final_voltage_plot),
    "show_final_synaptic_weights_plot": bool(show_final_synaptic_weights_plot),
    "show_start_vs_final_synaptic_weights_plot": bool(show_start_vs_final_synaptic_weights_plot),
    "show_postsynaptic_noise_cross_correlation_plot": bool(show_postsynaptic_noise_cross_correlation_plot),
    "show_windowed_voltage_plot": bool(show_windowed_voltage_plot),
    "show_shared_noise_line": bool(show_shared_noise_line),
    "needs_presynaptic_event_data": bool(needs_presynaptic_event_data),
    "needs_postsynaptic_event_data": bool(needs_postsynaptic_event_data),
    "cross_correlation_window_ms": float(cross_correlation_window_ms),
    "cross_correlation_plot_window_ms": float(cross_correlation_plot_window_ms),
    "window_duration_ms": float(window_duration_ms),
    "run_statistics": run_statistics,
}
np.savez_compressed(
    output_path,
    metadata=np.asarray(json.dumps(run_metadata)),
    voltage_time_ms=np.asarray(voltage_time_ms, dtype=float),
    membrane_voltage_trace=np.asarray(membrane_voltage_trace, dtype=float),
    correlated_group_noise_trace=np.asarray(correlated_group_noise_trace, dtype=float),
    postsynaptic_spike_times_ms=np.asarray(postsynaptic_spike_times_ms, dtype=float),
    presynaptic_event_times_ms=np.asarray(presynaptic_event_times_ms, dtype=float),
    presynaptic_event_total_weights=np.asarray(presynaptic_event_total_weights, dtype=float),
    relative_time_trace_ms=relative_time_trace_ms,
    presynaptic_event_count_trace=presynaptic_event_count_trace,
    postsynaptic_event_count_trace=postsynaptic_event_count_trace,
    initial_synaptic_weights=initial_synaptic_weights,
    final_synaptic_weights=neuron.synaptic_weights,
    input_group_labels=neuron.input_group_labels,
)
print(f"Saved simulation data to {output_path}")
