#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from collections.abc import Callable
import numpy as np
from dataclasses import dataclass

if __package__:
    from .plotting_statistics_utils import (
        _close_live_voltage_plot_handles,
        _close_live_weight_plot_handles,
        _initialize_live_voltage_plot_handles,
        _initialize_live_weight_plot_handles,
        _update_live_voltage_plot_handles,
        _update_live_weight_plot_handles,
    )
else:
    from plotting_statistics_utils import (
        _close_live_voltage_plot_handles,
        _close_live_weight_plot_handles,
        _initialize_live_voltage_plot_handles,
        _initialize_live_weight_plot_handles,
        _update_live_voltage_plot_handles,
        _update_live_weight_plot_handles,
    )

# Define the Neuron class.
class Neuron:
    def __init__(
        self,
        input_count,
        ltp_trace_tau,
        ltd_trace_tau,
        ltp_step_size,
        ltd_step_size_ratio,
        weight_ceiling,
        excitatory_decay_tau,
        resting_voltage,
        reset_voltage,
        excitatory_reversal_voltage,
        membrane_tau,
        spike_threshold,
        noise_multiplier,
        time_step_ms=1.0,
        synaptic_weight_decay_tau=np.inf,
        target_firing_rate_hz=None,
        initial_mean_drive=None,
        homeostatic_plasticity_step_size=None,
        homeostatic_plasticity_firing_rate_integration_tau=5000.0,
    ):
        # Model constants
        self.synapse_count = input_count
        self.ltp_trace_tau = ltp_trace_tau
        self.ltd_trace_tau = ltd_trace_tau
        self.ltp_step_size = ltp_step_size
        self.ltd_step_size_ratio = ltd_step_size_ratio
        self.weight_ceiling = weight_ceiling
        self.excitatory_trace = np.zeros(input_count)
        self.excitatory_decay_tau = excitatory_decay_tau
        self.resting_voltage = resting_voltage
        self.excitatory_reversal_voltage = excitatory_reversal_voltage
        self.membrane_tau = membrane_tau
        self.spike_threshold = spike_threshold
        self.noise_multiplier = noise_multiplier
        self.time_step_ms = time_step_ms
        if synaptic_weight_decay_tau is None:
            self.synaptic_weight_decay_tau = np.inf
        elif synaptic_weight_decay_tau <= 0:
            raise ValueError("synaptic_weight_decay_tau must be positive.")
        else:
            self.synaptic_weight_decay_tau = synaptic_weight_decay_tau

        # Simulation state
        self.membrane_voltage = resting_voltage
        self.reset_voltage = reset_voltage
        self.elapsed_time_ms = 0.0

        # Track group 1 correlated noise term over time.
        self.correlated_group_noise_level_hz = 0.0

        # STDP and synaptic state
        self.input_rates_hz = np.zeros(input_count)
        self.input_spike_probabilities = np.zeros(input_count)
        self.presynaptic_trace = np.zeros(input_count)
        self.postsynaptic_trace = 0.0
        self.postsynaptic_times_ms = []
        self.last_presynaptic_spike_times_ms = np.ones(input_count) * -np.inf
        self._presynaptic_weight_delta = np.zeros(input_count)

        # For efficienty purposes, precomupte
        self._cached_excitatory_decay = np.exp(-time_step_ms / excitatory_decay_tau)

        # Input grouping state (set via configure_inputs)
        self.input_group_labels = None
        self.average_correlation_time_ms = None
        self.group_correlation_flags = None
        self.group_refresh_intervals_ms = None

        # Target firing rate for homeostatic plasticity
        self.target_firing_rate_hz = target_firing_rate_hz

        # ḡ (mean drive) ≈ N_eff · w̄ · r (input firing rate) · τ_s (synaptic decay time constant)
        if initial_mean_drive is None:
            self.initial_mean_drive = 0.5 # This is arbitrary, but I plan to pass a value most of the time so I'll leave it for now
        else:
            self.initial_mean_drive = initial_mean_drive

        self.homeostatic_plasticity_step_size = homeostatic_plasticity_step_size
        self.homeostatic_plasticity_firing_rate_integration_tau = homeostatic_plasticity_firing_rate_integration_tau
        self.show_homeostatic_plasticity_updates = True
        self.recent_firing_rate_hz = 0.0
        if target_firing_rate_hz is None and homeostatic_plasticity_step_size is None:
            self.homeostatic_plasticity_enabled = False
        elif target_firing_rate_hz is not None and homeostatic_plasticity_step_size is not None:
            self.homeostatic_plasticity_enabled = True
        else:
            raise ValueError("Both target_firing_rate_hz and homeostatic_plasticity_step_size must be set to enable homeostatic plasticity.")

        self.presynaptic_weight_delta_rule = self.default_presynaptic_weight_delta_rule
        self.postsynaptic_weight_delta_rule = self.default_postsynaptic_weight_delta_rule

    def _draw_refresh_interval_ms(self):
        assert self.average_correlation_time_ms is not None, "average_correlation_time_ms must be set before drawing refresh intervals."
        return round(max(1, self.average_correlation_time_ms + np.random.randn()))

    def _rate_to_spike_probability(self, rates_hz, time_step_ms):
        return 1 - np.exp(-rates_hz * (time_step_ms / 1000.0))

    def _refresh_uncorrelated_group_rates(self, group_number, time_step_ms):
        group_mask = self.input_group_labels == group_number
        if not np.any(group_mask):
            return

        independent_noise_samples = np.random.randn(np.sum(group_mask))
        self.input_rates_hz[group_mask] = self.base_presynaptic_cortical_firing_rate_per_ms * (1 + self.noise_multiplier * independent_noise_samples)
        self.input_rates_hz[group_mask] = np.maximum(self.input_rates_hz[group_mask], 0)
        self.input_spike_probabilities[group_mask] = self._rate_to_spike_probability(self.input_rates_hz[group_mask], time_step_ms)

        if group_number == 1:
            self.correlated_group_noise_level_hz = 0.0

    def _refresh_correlated_group_rates(self, group_number, time_step_ms):
        group_mask = self.input_group_labels == group_number
        if not np.any(group_mask):
            return

        shared_noise_sample = np.random.randn()
        independent_noise_samples = np.random.randn(np.sum(group_mask))

        shared_noise_component = self.noise_multiplier * self.shared_noise_ratio * shared_noise_sample

        self.input_rates_hz[group_mask] = self.base_presynaptic_cortical_firing_rate_per_ms * (
            1 + self.noise_multiplier * independent_noise_samples + shared_noise_component
        )
        self.input_rates_hz[group_mask] = np.maximum(self.input_rates_hz[group_mask], 0)
        self.input_spike_probabilities[group_mask] = self._rate_to_spike_probability(self.input_rates_hz[group_mask], time_step_ms)

        if group_number == 1:
            self.correlated_group_noise_level_hz = float(self.base_presynaptic_cortical_firing_rate_per_ms * shared_noise_component)

    def configure_inputs(
        self,
        base_presynaptic_cortical_firing_rate_per_ms,
        shared_noise_ratio,
        input_group_labels,
        average_correlation_time_ms,
        group_correlation_flags=None,
        time_step_ms=None,
    ):
        self.base_presynaptic_cortical_firing_rate_per_ms = base_presynaptic_cortical_firing_rate_per_ms
        self.shared_noise_ratio = shared_noise_ratio

        # Mean drive scales with N * w, but variance scales with N * w^2.
        # Therefore by scaling the initial weights with 1/N, we can keep
        # the mean drive constant while reducing the variance of individual
        # inputs as N increases.
        self.synaptic_weights = 2 * np.random.rand(self.synapse_count) * self.initial_mean_drive / (self.synapse_count * (base_presynaptic_cortical_firing_rate_per_ms / 1000) * self.excitatory_decay_tau)

        input_group_labels = np.asarray(input_group_labels)
        if input_group_labels.shape[0] != self.synapse_count:
            raise ValueError("input_group_labels must have length input_count")

        self.input_group_labels = input_group_labels
        self.average_correlation_time_ms = average_correlation_time_ms

        if time_step_ms is not None:
            self.time_step_ms = time_step_ms
            self._cached_excitatory_decay = np.exp(-self.time_step_ms / self.excitatory_decay_tau)

        if group_correlation_flags is None:
            highest_group_label = int(np.max(input_group_labels))
            if highest_group_label < 1:
                raise ValueError("input_group_labels must contain at least one group labeled >= 1")
            group_correlation_flags = [True] * highest_group_label

        self.group_correlation_flags = list(group_correlation_flags)
        self.group_refresh_intervals_ms = [self._draw_refresh_interval_ms() for _ in self.group_correlation_flags]
        self.group_last_refresh_ms = [self.elapsed_time_ms] * len(self.group_correlation_flags)

        for group_index, is_group_correlated in enumerate(self.group_correlation_flags):
            group_number = group_index + 1
            if is_group_correlated:
                self._refresh_correlated_group_rates(group_number, self.time_step_ms)
            else:
                self._refresh_uncorrelated_group_rates(group_number, self.time_step_ms)

    # indicate the types (the same as the default functions) in the set_weight_delta_rules method signature:
    def set_weight_delta_rules(self, 
                               presynaptic_weight_delta_rule: Callable[[np.ndarray], np.ndarray] | None = None, 
                               postsynaptic_weight_delta_rule: Callable[[bool], np.ndarray] | None = None
        ):
        if presynaptic_weight_delta_rule is not None:
            self.presynaptic_weight_delta_rule = presynaptic_weight_delta_rule
        if postsynaptic_weight_delta_rule is not None:
            self.postsynaptic_weight_delta_rule = postsynaptic_weight_delta_rule

    def default_presynaptic_weight_delta_rule(self, presynaptic_spike_events):
        self._presynaptic_weight_delta.fill(0.0)
        self._presynaptic_weight_delta[presynaptic_spike_events] = -(
            self.ltd_step_size() * self.postsynaptic_trace # * self.weight_ceiling
        )
        return self._presynaptic_weight_delta

    def default_postsynaptic_weight_delta_rule(self, postsynaptic_spike_flag):
        if not postsynaptic_spike_flag:
            return np.zeros(self.synapse_count)
        return self.ltp_step_size * self.presynaptic_trace.copy() # * self.weight_ceiling

    def calculate_weight_delta_on_presynaptic_spike(self, presynaptic_spike_events):
        return self.presynaptic_weight_delta_rule(presynaptic_spike_events)

    def calculate_weight_delta_on_postsynaptic_spike(self, postsynaptic_spike_flag):
        return self.postsynaptic_weight_delta_rule(postsynaptic_spike_flag)

    def calculate_postsynaptic_trace_delta(self, postsynaptic_spike_flag):
        return (-self.postsynaptic_trace + postsynaptic_spike_flag) / self.ltd_trace_tau
    
    def calculate_recent_postsynaptic_firing_rate(self, window_ms):
        # DEPRECATED: This method is no longer used for homeostatic plasticity updates, but can be used for analysis or custom update rules. It calculates the average firing rate over the past window_ms milliseconds based on recorded postsynaptic spike times.
        if window_ms <= 0:
            raise ValueError("window_ms must be positive")
        time_threshold_ms = self.elapsed_time_ms - window_ms
        if time_threshold_ms < 0:
            return -1  # Not enough time has elapsed to calculate a valid firing rate
        
        recent_spike_count = sum(spike_time >= time_threshold_ms for spike_time in self.postsynaptic_times_ms)
        return recent_spike_count / (window_ms / 1000.0)
    
    def ltd_step_size(self):
        return self.ltd_step_size_ratio * self.ltp_step_size
    
    def update_homeostatic_plasticity(self):
        if not self.homeostatic_plasticity_enabled:
            return
        assert self.target_firing_rate_hz is not None and self.homeostatic_plasticity_step_size is not None, "Homeostatic plasticity parameters must be set to update ltd_step_size_ratio."
        
        if self.elapsed_time_ms < self.homeostatic_plasticity_firing_rate_integration_tau:
            return  # Not enough time has elapsed to have a reliable firing rate estimate

        firing_rate_error = self.target_firing_rate_hz - self.recent_firing_rate_hz
        homeostatic_weight_delta = self.homeostatic_plasticity_step_size * firing_rate_error
        
        # Update the ratio of LTD and LTP step sizes to homeostatically adjust overall excitability.
        # self.ltd_step_size_ratio -= homeostatic_weight_delta
        self.ltd_step_size_ratio *= (1 - homeostatic_weight_delta)

        if self.show_homeostatic_plasticity_updates and self.elapsed_time_ms % 5000 == 0:
            print(f"\rUpdated ltd_step_size_ratio to {self.ltd_step_size_ratio:.4f} based on recent firing rate of {self.recent_firing_rate_hz:.2f} Hz (error: {firing_rate_error:.2f} Hz) at time {self.elapsed_time_ms}", end="")

    def tick(
        self,
        presynaptic_spike_events=None,
        *,
        firing_rate_hz=None,
        copy_results=True,
        include_postsynaptic_history=True,
    ):
        if self.input_group_labels is None or self.group_refresh_intervals_ms is None:
            raise ValueError("Call configure_inputs(input_group_labels, average_correlation_time_ms, ...) before tick().")
        if firing_rate_hz is not None and (not np.isfinite(firing_rate_hz) or firing_rate_hz < 0):
            raise ValueError("firing_rate_hz must be a finite, non-negative value.")

        self.elapsed_time_ms += self.time_step_ms

        # Randomly determine which presynaptic neurons spike based on their current probabilities.
        if presynaptic_spike_events is None:
            presynaptic_spike_events = np.random.rand(self.synapse_count) <= self.input_spike_probabilities

        # Presynaptic spikes and presynaptic trace update.
        self.last_presynaptic_spike_times_ms[presynaptic_spike_events] = self.elapsed_time_ms
        self.presynaptic_trace += (-self.presynaptic_trace * self.time_step_ms + presynaptic_spike_events) / self.ltp_trace_tau

        # Sum exponentially decaying EPSCs from all presynaptic spikes.
        self.excitatory_trace *= self._cached_excitatory_decay

        self.excitatory_trace[presynaptic_spike_events] += 1.0
        total_excitatory_conductance = float(np.dot(self.synaptic_weights, self.excitatory_trace))

        # Leaky membrane potential update.
        membrane_voltage_delta = (
            self.resting_voltage - self.membrane_voltage
            + total_excitatory_conductance * (self.excitatory_reversal_voltage - self.membrane_voltage)
        ) * self.time_step_ms / self.membrane_tau
        self.membrane_voltage += membrane_voltage_delta

        # Postsynaptic spike and weight update.
        postsynaptic_spike_flag = 0
        postsynaptic_weight_delta = np.zeros(self.synapse_count)

        rate_override_spike = (
            firing_rate_hz is not None
            and np.random.rand() < min(firing_rate_hz * self.time_step_ms / 1000.0, 1.0)
        )
        if self.membrane_voltage >= self.spike_threshold or rate_override_spike:
            self.membrane_voltage = self.reset_voltage
            postsynaptic_spike_flag = 1
            self.postsynaptic_times_ms.append(float(self.elapsed_time_ms))

            postsynaptic_weight_delta = self.calculate_weight_delta_on_postsynaptic_spike(postsynaptic_spike_flag)

            self.synaptic_weights += postsynaptic_weight_delta

        # Update postsynaptic trace.
        self.postsynaptic_trace += (-self.postsynaptic_trace * self.time_step_ms + postsynaptic_spike_flag) / self.ltd_trace_tau

        # Update firing rate trace for homeostatic plasticity.
        instantaneous_rate_hz = (postsynaptic_spike_flag) * (1000 / self.time_step_ms)  # Convert spike occurrence to instantaneous firing rate in Hz
        recent_firing_rate_delta = (
            instantaneous_rate_hz - self.recent_firing_rate_hz
        ) * (self.time_step_ms / self.homeostatic_plasticity_firing_rate_integration_tau)
        
        self.recent_firing_rate_hz += recent_firing_rate_delta

        # Update homeostatic plasticity if enabled.
        if self.homeostatic_plasticity_enabled:
            self.update_homeostatic_plasticity()

        # Presynaptic-triggered weight update.
        presynaptic_weight_delta = self.calculate_weight_delta_on_presynaptic_spike(presynaptic_spike_events)
        self.synaptic_weights += presynaptic_weight_delta
        if np.isfinite(self.synaptic_weight_decay_tau):
            decay_factor = np.exp(-self.time_step_ms / self.synaptic_weight_decay_tau)
            self.synaptic_weights *= decay_factor  # Exponential decay from decay time constant

        # Clamp weights
        self.synaptic_weights = np.clip(self.synaptic_weights, 0, self.weight_ceiling)

        # Periodically redraw each input group's rates.
        for group_index, is_group_correlated in enumerate(self.group_correlation_flags):
            if self.elapsed_time_ms - self.group_last_refresh_ms[group_index] >= self.group_refresh_intervals_ms[group_index]:
                group_number = group_index + 1
                if is_group_correlated:
                    self._refresh_correlated_group_rates(group_number, self.time_step_ms)
                else:
                    self._refresh_uncorrelated_group_rates(group_number, self.time_step_ms)
                self.group_last_refresh_ms[group_index] = self.elapsed_time_ms
                self.group_refresh_intervals_ms[group_index] = self._draw_refresh_interval_ms()

        return {
            "postsynaptic_spike": bool(postsynaptic_spike_flag),
            "membrane_voltage": float(self.membrane_voltage),
            "total_excitatory_conductance": float(total_excitatory_conductance),
            "presynaptic_spike_events": presynaptic_spike_events,
            "postsynaptic_weight_delta": postsynaptic_weight_delta,
            "presynaptic_weight_delta": presynaptic_weight_delta,
            "synaptic_weights": self.synaptic_weights.copy() if copy_results else self.synaptic_weights,
            "postsynaptic_spike_events": (
                np.asarray(self.postsynaptic_times_ms, dtype=float).copy()
                if include_postsynaptic_history and copy_results
                else np.asarray(self.postsynaptic_times_ms, dtype=float)
                if include_postsynaptic_history
                else np.array([], dtype=float)
            ),
            "correlated_group_noise": float(self.correlated_group_noise_level_hz),
        }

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
        "synapse_count": int(neuron.synapse_count),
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
            simulation_data = neuron.tick(
                copy_results=False,
                include_postsynaptic_history=trace_config.record_postsynaptic_spike_lines,
            )
        else:
            simulation_data = neuron.tick(
                presynaptic_event_provider(),
                copy_results=False,
                include_postsynaptic_history=trace_config.record_postsynaptic_spike_lines,
            )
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
            print(f"\rElapsed time: {elapsed_time_ms:.1f} ms / {trace_config.simulation_duration_ms:.1f} ms", end="")
            
        previous_layer_spike_events = None

        for layer_index, neuron_layer in enumerate(neuron_layers):
            postsynaptic_spike_events = []

            for neuron_index, neuron in enumerate(neuron_layer):
                if layer_index == 0:
                    simulation_data = neuron.tick(
                        input_generator.generate_next_activity(),
                        copy_results=False,
                        include_postsynaptic_history=trace_config.record_postsynaptic_spike_lines,
                    )
                else:
                    simulation_data = neuron.tick(
                        previous_layer_spike_events,
                        copy_results=False,
                        include_postsynaptic_history=trace_config.record_postsynaptic_spike_lines,
                    )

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

