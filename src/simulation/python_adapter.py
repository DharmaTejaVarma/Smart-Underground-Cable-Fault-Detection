"""Physics-based Python underground cable simulation adapter using coupled pi-sections."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import linalg

from src.core.exceptions import SimulationError
from src.core.logging import get_logger
from src.simulation.base import (
    CHANNEL_NAMES,
    BaseSimulationEngine,
    OperatingClass,
    SimulationMetadata,
    SimulationRequest,
    SimulationResult,
)
from src.simulation.matlab_adapter import compute_channel_summaries

logger = get_logger("simulation.python_adapter")

PHASE_INDEX = {"A": 0, "B": 1, "C": 2}

PYTHON_ASSUMPTIONS = [
    "Three-phase underground cable is discretized into coupled lumped-parameter pi-sections "
    "with exact node placement at fault_location_km.",
    "Per-unit-length R, L, C, G parameters are constant at nominal power frequency (no skin-effect "
    "or frequency-dependent modal dispersion).",
    "Zero-sequence coupling is approximated via constant sequence scaling factors "
    "(zero_sequence_factor_r, _l, _c) rather than Carson's earth-return equations.",
    "Sending end is modeled as a balanced stiff 50 Hz Thevenin source (Rs, Ls); receiving end "
    "is modeled as a balanced passive three-phase RL load.",
    "Pre-fault steady state is initialized analytically from AC phasor solution; switching transients "
    "use Critical Damping Adjustment (Backward Euler half-steps) plus Trapezoidal integration.",
    "HIGH_R faults optionally model deterministic voltage-dependent soil/arc conductance modulation "
    "without arbitrary random noise.",
]

PYTHON_LIMITATIONS = [
    "Simplified lumped pi-cascade Python model: NOT equivalent to a validated electromagnetic "
    "transient simulation (e.g., MATLAB/Simulink Simscape, EMTP-RV, or PSCAD).",
    "Does not capture frequency-dependent sheath bonding transients, dielectric hysteresis, "
    "or high-frequency traveling-wave attenuation above the pi-section cutoff frequency.",
    "Does not model CT/VT magnetic saturation, measurement sensor bandwidth limits, or stochastic arc plasma.",
]


def _symmetric_3x3(zero_seq: float, pos_seq: float) -> np.ndarray:
    """Construct symmetric 3x3 phase matrix from zero- and positive-sequence scalars."""
    diag = (zero_seq + 2.0 * pos_seq) / 3.0
    off = (zero_seq - pos_seq) / 3.0
    mat = np.full((3, 3), off, dtype=np.float64)
    np.fill_diagonal(mat, diag)
    return mat


def _build_fault_conductance_matrix(request: SimulationRequest) -> tuple[np.ndarray, float]:
    """Build 3x3 nodal fault conductance matrix (S) and linear baseline scale for HIGH_R."""
    g_fault = np.zeros((3, 3), dtype=np.float64)
    op = request.operating_class
    if op == OperatingClass.HEALTHY:
        return g_fault, 0.0

    r_f = float(request.fault_resistance_ohm or 10.0)
    phases = [PHASE_INDEX[p] for p in (request.fault_phases or ())]

    if op == OperatingClass.LG:
        p = phases[0]
        g_fault[p, p] = 1.0 / r_f
        return g_fault, 0.0

    if op == OperatingClass.LL:
        p, q = phases[0], phases[1]
        g_val = 1.0 / r_f
        g_fault[p, p] += g_val
        g_fault[q, q] += g_val
        g_fault[p, q] -= g_val
        g_fault[q, p] -= g_val
        return g_fault, 0.0

    if op == OperatingClass.LLG:
        p, q = phases[0], phases[1]
        r_g = float(request.ground_resistance_ohm or r_f)
        g_p = 1.0 / r_f
        g_g = 1.0 / r_g
        g_sum = 2.0 * g_p + g_g
        diag = g_p - (g_p * g_p) / g_sum
        off = -(g_p * g_p) / g_sum
        g_fault[p, p] += diag
        g_fault[q, q] += diag
        g_fault[p, q] += off
        g_fault[q, p] += off
        return g_fault, 0.0

    if op == OperatingClass.LLL:
        g_val = 1.0 / r_f
        for idx in phases:
            g_fault[idx, idx] = g_val
        return g_fault, 0.0

    if op == OperatingClass.HIGH_R:
        # Center linear part at 0.7/Rf when nonlinear arc modulation is enabled to keep
        # fixed-point nonlinear perturbation small and rapidly convergent.
        base_scale = 0.7 if request.high_r_nonlinear_arc else 1.0
        g_val = base_scale / r_f
        for idx in phases:
            g_fault[idx, idx] = g_val
        return g_fault, 1.0 / r_f

    raise SimulationError(f"Unsupported operating class: {op}")


@dataclass(slots=True)
class _CircuitMatrices:
    """Assembled continuous-time state-space matrices M*dx/dt = A*x + B*u(t)."""

    num_nodes: int
    num_sections: int
    fault_node_idx: int
    m_mat: np.ndarray
    a_pre: np.ndarray
    a_fault: np.ndarray
    b_mat: np.ndarray
    has_src_inductance: bool
    has_load_inductance: bool
    src_offset: int | None
    load_offset: int | None
    r_src: float
    r_load: float
    v_peak: float
    omega: float
    fault_phase_indices: tuple[int, ...]
    high_r_base_g: float
    high_r_nonlinear: bool


def _assemble_circuit(request: SimulationRequest) -> _CircuitMatrices:
    """Assemble coupled 3-phase multi-section pi-cascade matrices."""
    cable = request.cable
    sl = request.source_load
    omega = 2.0 * np.pi * cable.nominal_frequency_hz
    v_ll = cable.rated_voltage_kv * 1e3
    v_peak = float(np.sqrt(2.0 / 3.0) * v_ll)

    # Split pi-sections so fault_node_idx lies at exact fault_location_km.
    n_total = request.num_pi_sections
    if request.operating_class == OperatingClass.HEALTHY:
        n_up = n_total // 2
        n_down = n_total - n_up
        x_fault = cable.length_km * (n_up / n_total)
    else:
        x_fault = request.fault_location_km
        n_up = max(1, min(n_total - 1, int(round(n_total * x_fault / cable.length_km))))
        n_down = n_total - n_up

    dx_up = x_fault / n_up
    dx_down = (cable.length_km - x_fault) / n_down
    section_lengths = [dx_up] * n_up + [dx_down] * n_down
    num_nodes = n_total + 1
    fault_node_idx = n_up

    # Per-km 3x3 symmetric cable parameter matrices.
    r1 = cable.resistance_ohm_per_km
    l1 = cable.inductance_mh_per_km * 1e-3
    c1 = cable.capacitance_uf_per_km * 1e-6
    g1 = cable.conductance_s_per_km

    r_per_km = _symmetric_3x3(cable.zero_sequence_factor_r * r1, r1)
    l_per_km = _symmetric_3x3(cable.zero_sequence_factor_l * l1, l1)
    c_per_km = _symmetric_3x3(cable.zero_sequence_factor_c * c1, c1)
    g_per_km = np.eye(3, dtype=np.float64) * g1

    # Source & load impedance values.
    r_src = sl.source_resistance_ohm
    l_src = sl.source_inductance_mh * 1e-3
    has_src_ind = l_src > 0.0

    s_load_va = (sl.load_power_mw * 1e6) / sl.load_power_factor
    z_load_mag = (v_ll * v_ll) / s_load_va
    r_load = z_load_mag * sl.load_power_factor
    x_load = z_load_mag * float(np.sqrt(max(0.0, 1.0 - sl.load_power_factor**2)))
    l_load = x_load / omega
    has_load_ind = l_load > 1e-9

    # State layout:
    # [v_0..v_N (3*(N+1)), i_sec_0..i_sec_{N-1} (3*N), i_src? (3), i_load? (3)]
    v_dim = 3 * num_nodes
    i_sec_offset = v_dim
    dim = v_dim + 3 * n_total
    src_offset = dim if has_src_ind else None
    if has_src_ind:
        dim += 3
    load_offset = dim if has_load_ind else None
    if has_load_ind:
        dim += 3

    m_mat = np.zeros((dim, dim), dtype=np.float64)
    a_pre = np.zeros((dim, dim), dtype=np.float64)
    b_mat = np.zeros((dim, 3), dtype=np.float64)

    # Node shunt capacitance & conductance blocks.
    for k in range(num_nodes):
        adj_len = 0.0
        if k > 0:
            adj_len += 0.5 * section_lengths[k - 1]
        if k < n_total:
            adj_len += 0.5 * section_lengths[k]
        sl_v = slice(3 * k, 3 * (k + 1))
        m_mat[sl_v, sl_v] = adj_len * c_per_km
        a_pre[sl_v, sl_v] = -adj_len * g_per_km

    # Cable section series RL KVL and KCL couplings.
    eye3 = np.eye(3, dtype=np.float64)
    for j, dx in enumerate(section_lengths):
        sl_vj = slice(3 * j, 3 * (j + 1))
        sl_vj1 = slice(3 * (j + 1), 3 * (j + 2))
        sl_ij = slice(i_sec_offset + 3 * j, i_sec_offset + 3 * (j + 1))

        # KCL on adjacent nodes: node j loses i_sec_j, node j+1 gains i_sec_j.
        a_pre[sl_vj, sl_ij] -= eye3
        a_pre[sl_vj1, sl_ij] += eye3

        # KVL on section j: L_j d(i_sec_j)/dt = v_j - v_{j+1} - R_j i_sec_j
        m_mat[sl_ij, sl_ij] = dx * l_per_km
        a_pre[sl_ij, sl_vj] += eye3
        a_pre[sl_ij, sl_vj1] -= eye3
        a_pre[sl_ij, sl_ij] -= dx * r_per_km

    # Sending-end Thevenin source coupling at node 0.
    sl_v0 = slice(0, 3)
    if has_src_ind and src_offset is not None:
        sl_isrc = slice(src_offset, src_offset + 3)
        a_pre[sl_v0, sl_isrc] += eye3
        m_mat[sl_isrc, sl_isrc] = l_src * eye3
        a_pre[sl_isrc, sl_v0] -= eye3
        a_pre[sl_isrc, sl_isrc] -= r_src * eye3
        b_mat[sl_isrc, :] = eye3
    else:
        g_src = (1.0 / r_src) * eye3
        a_pre[sl_v0, sl_v0] -= g_src
        b_mat[sl_v0, :] = g_src

    # Receiving-end three-phase RL load coupling at node N.
    sl_vn = slice(3 * n_total, 3 * (n_total + 1))
    if has_load_ind and load_offset is not None:
        sl_iload = slice(load_offset, load_offset + 3)
        a_pre[sl_vn, sl_iload] -= eye3
        m_mat[sl_iload, sl_iload] = l_load * eye3
        a_pre[sl_iload, sl_vn] += eye3
        a_pre[sl_iload, sl_iload] -= r_load * eye3
    else:
        a_pre[sl_vn, sl_vn] -= (1.0 / r_load) * eye3

    # Post-fault A matrix adds nodal fault conductance at fault_node_idx.
    a_fault = a_pre.copy()
    g_fault, high_r_full_g = _build_fault_conductance_matrix(request)
    sl_vf = slice(3 * fault_node_idx, 3 * (fault_node_idx + 1))
    a_fault[sl_vf, sl_vf] -= g_fault

    fault_phase_indices = tuple(PHASE_INDEX[p] for p in (request.fault_phases or ()))
    return _CircuitMatrices(
        num_nodes=num_nodes,
        num_sections=n_total,
        fault_node_idx=fault_node_idx,
        m_mat=m_mat,
        a_pre=a_pre,
        a_fault=a_fault,
        b_mat=b_mat,
        has_src_inductance=has_src_ind,
        has_load_inductance=has_load_ind,
        src_offset=src_offset,
        load_offset=load_offset,
        r_src=r_src,
        r_load=r_load,
        v_peak=v_peak,
        omega=omega,
        fault_phase_indices=fault_phase_indices,
        high_r_base_g=high_r_full_g,
        high_r_nonlinear=(
            request.operating_class == OperatingClass.HIGH_R and request.high_r_nonlinear_arc
        ),
    )


def _source_waveforms(time_s: np.ndarray, v_peak: float, omega: float) -> np.ndarray:
    """Generate balanced positive-sequence 3-phase source voltages of shape (N, 3)."""
    phase_offsets = np.array([0.0, -2.0 * np.pi / 3.0, 2.0 * np.pi / 3.0], dtype=np.float64)
    return v_peak * np.sin(omega * time_s[:, None] + phase_offsets[None, :])


def _compute_initial_steady_state(circuit: _CircuitMatrices) -> np.ndarray:
    """Solve exact AC phasor steady state (j*omega*M - A_pre) X = B U at t=0."""
    phase_offsets = np.array([0.0, -2.0 * np.pi / 3.0, 2.0 * np.pi / 3.0], dtype=np.float64)
    # sin(wt + phi) = Re(-j * e^{j*phi} * e^{j*wt})
    u_phasor = -1j * circuit.v_peak * np.exp(1j * phase_offsets)
    lhs = 1j * circuit.omega * circuit.m_mat - circuit.a_pre
    rhs = circuit.b_mat @ u_phasor
    x_phasor = linalg.solve(lhs, rhs)
    return np.real(x_phasor).astype(np.float64)


def _high_r_nonlinear_residual(
    x_vec: np.ndarray,
    circuit: _CircuitMatrices,
) -> np.ndarray:
    """Compute nonlinear fault current perturbation vector at fault_node_idx for HIGH_R."""
    out = np.zeros_like(x_vec)
    if not circuit.high_r_nonlinear:
        return out
    sl_vf = slice(3 * circuit.fault_node_idx, 3 * circuit.fault_node_idx + 3)
    v_fault = x_vec[sl_vf]
    v_ign = 0.35 * circuit.v_peak
    g_full = circuit.high_r_base_g
    g_linear_part = 0.7 * g_full
    for p in circuit.fault_phase_indices:
        vp = v_fault[p]
        g_eff = g_full * (0.4 + 0.6 * float(np.tanh(vp / v_ign) ** 2))
        # Positive residual current subtracted from KCL RHS: (g_eff - g_linear_part) * v_p.
        out[3 * circuit.fault_node_idx + p] = (g_eff - g_linear_part) * vp
    return out


class PythonCableSimulationEngine(BaseSimulationEngine):
    """Coupled multi-section pi-cascade underground cable simulation engine in Python."""

    BACKEND_VERSION = "1.0.0"

    @property
    def backend_name(self) -> str:
        return "python_pi_cascade"

    def is_available(self) -> bool:
        return True

    def availability_details(self) -> dict[str, Any]:
        return {
            "backend_name": self.backend_name,
            "available": True,
            "reasons": [],
        }

    def get_capabilities(self) -> dict[str, Any]:
        return {
            "backend_name": self.backend_name,
            "available": True,
            "is_validated_emt": False,
            "operating_classes": [item.value for item in OperatingClass],
            "channels": list(CHANNEL_NAMES),
            "solver": "AC phasor init + Critical Damping Adjustment + Trapezoidal integration",
        }

    def run(self, request: SimulationRequest) -> SimulationResult:
        started = time.perf_counter()
        dt = 1.0 / request.sampling_rate_hz
        num_samples = int(round(request.duration_sec * request.sampling_rate_hz))
        if num_samples < 10:
            raise SimulationError(
                f"Simulation produced too few samples ({num_samples}) for duration={request.duration_sec}s "
                f"and fs={request.sampling_rate_hz} Hz."
            )

        time_s = np.arange(num_samples, dtype=np.float64) * dt

        try:
            circuit = _assemble_circuit(request)
            x0 = _compute_initial_steady_state(circuit)
        except Exception as exc:
            logger.exception("Failed to assemble or initialize underground cable circuit.")
            raise SimulationError(
                f"Circuit assembly or steady-state initialization failed: {exc}",
                details={"operating_class": request.operating_class.value},
            ) from exc

        # Determine exact physical fault inception sample index from inception angle.
        fault_step_idx: int | None = None
        actual_inception_time: float | None = None
        if request.operating_class != OperatingClass.HEALTHY:
            theta_rad = np.deg2rad(request.inception_angle_deg % 360.0)
            k_cycle = int(
                np.ceil((circuit.omega * request.pre_fault_duration_sec - theta_rad) / (2.0 * np.pi))
            )
            t_fault_exact = float((theta_rad + 2.0 * np.pi * k_cycle) / circuit.omega)
            fault_step_idx = int(round(t_fault_exact * request.sampling_rate_hz))
            if fault_step_idx >= num_samples - 2:
                raise SimulationError(
                    "Simulation duration is too short for the configured pre-fault window "
                    "and inception angle.",
                    details={
                        "duration_sec": request.duration_sec,
                        "pre_fault_duration_sec": request.pre_fault_duration_sec,
                        "inception_angle_deg": request.inception_angle_deg,
                        "computed_fault_time_sec": t_fault_exact,
                    },
                )
            fault_step_idx = max(1, fault_step_idx)
            actual_inception_time = float(time_s[fault_step_idx])

        u_all = _source_waveforms(time_s, circuit.v_peak, circuit.omega)
        bu_all = u_all @ circuit.b_mat.T  # shape (num_samples, dim)

        dim = circuit.m_mat.shape[0]
        states = np.zeros((num_samples, dim), dtype=np.float64)
        states[0] = x0

        try:
            half_dt = 0.5 * dt
            p_pre = circuit.m_mat - half_dt * circuit.a_pre
            q_pre = circuit.m_mat + half_dt * circuit.a_pre
            lu_pre = linalg.lu_factor(p_pre, check_finite=False)
            t_pre = linalg.lu_solve(lu_pre, q_pre, check_finite=False)

            pre_end = fault_step_idx if fault_step_idx is not None else num_samples - 1
            if pre_end > 0:
                bu_sum_pre = half_dt * (bu_all[:pre_end] + bu_all[1 : pre_end + 1])
                drive_pre = linalg.lu_solve(lu_pre, bu_sum_pre.T, check_finite=False).T
                x_curr = x0
                for k in range(pre_end):
                    x_curr = t_pre @ x_curr + drive_pre[k]
                    states[k + 1] = x_curr

            # 2. Fault switching & post-fault integration.
            if fault_step_idx is not None:
                p_fault = circuit.m_mat - half_dt * circuit.a_fault
                q_fault = circuit.m_mat + half_dt * circuit.a_fault
                lu_fault = linalg.lu_factor(p_fault, check_finite=False)

                # Critical Damping Adjustment (CDA): two Backward Euler half-steps at discontinuity
                # to eliminate numerical trapezoidal ringing at switching instant.
                t_mid = time_s[fault_step_idx] + half_dt
                u_mid = _source_waveforms(np.array([t_mid]), circuit.v_peak, circuit.omega)[0]
                bu_mid = circuit.b_mat @ u_mid

                x_half = self._solve_backward_euler_half(
                    lu_fault, circuit, states[fault_step_idx], bu_mid, half_dt
                )
                states[fault_step_idx + 1] = self._solve_backward_euler_half(
                    lu_fault, circuit, x_half, bu_all[fault_step_idx + 1], half_dt
                )

                post_start = fault_step_idx + 1
                if post_start < num_samples - 1:
                    t_fault = linalg.lu_solve(lu_fault, q_fault, check_finite=False)
                    bu_sum_post = half_dt * (
                        bu_all[post_start : num_samples - 1] + bu_all[post_start + 1 : num_samples]
                    )
                    drive_post = linalg.lu_solve(lu_fault, bu_sum_post.T, check_finite=False).T
                    if not circuit.high_r_nonlinear:
                        x_curr = states[post_start]
                        for offset_k in range(num_samples - 1 - post_start):
                            x_curr = t_fault @ x_curr + drive_post[offset_k]
                            states[post_start + offset_k + 1] = x_curr
                    else:
                        p_inv_half_dt = half_dt * linalg.lu_solve(
                            lu_fault, np.eye(dim, dtype=np.float64), check_finite=False
                        )
                        for offset_k, k in enumerate(range(post_start, num_samples - 1)):
                            nl_curr = _high_r_nonlinear_residual(states[k], circuit)
                            base_x = (
                                t_fault @ states[k]
                                + drive_post[offset_k]
                                - p_inv_half_dt @ nl_curr
                            )
                            x_next = base_x
                            for _ in range(3):
                                nl_next = _high_r_nonlinear_residual(x_next, circuit)
                                x_refined = base_x - p_inv_half_dt @ nl_next
                                if np.max(np.abs(x_refined - x_next)) < 1e-9:
                                    x_next = x_refined
                                    break
                                x_next = x_refined
                            states[k + 1] = x_next
        except Exception as exc:
            logger.exception("Numerical integration failure during cable fault simulation.")
            raise SimulationError(
                f"Numerical solver failed during simulation: {exc}",
                details={"operating_class": request.operating_class.value},
            ) from exc

        if not np.all(np.isfinite(states)):
            raise SimulationError(
                "Simulation state diverged to non-finite values.",
                details={"operating_class": request.operating_class.value},
            )

        # Extract 6-channel waveforms at requested measurement end.
        if request.measurement_end == "sending":
            v_out = states[:, 0:3]
            if circuit.has_src_inductance and circuit.src_offset is not None:
                i_out = states[:, circuit.src_offset : circuit.src_offset + 3]
            else:
                i_out = (u_all - v_out) / circuit.r_src
        else:
            vn_start = 3 * (circuit.num_nodes - 1)
            v_out = states[:, vn_start : vn_start + 3]
            if circuit.has_load_inductance and circuit.load_offset is not None:
                i_out = states[:, circuit.load_offset : circuit.load_offset + 3]
            else:
                i_out = v_out / circuit.r_load

        channels = {
            "Va": np.ascontiguousarray(v_out[:, 0], dtype=np.float64),
            "Vb": np.ascontiguousarray(v_out[:, 1], dtype=np.float64),
            "Vc": np.ascontiguousarray(v_out[:, 2], dtype=np.float64),
            "Ia": np.ascontiguousarray(i_out[:, 0], dtype=np.float64),
            "Ib": np.ascontiguousarray(i_out[:, 1], dtype=np.float64),
            "Ic": np.ascontiguousarray(i_out[:, 2], dtype=np.float64),
        }

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        pre_samples = (
            fault_step_idx
            if fault_step_idx is not None
            else int(round(request.pre_fault_duration_sec * request.sampling_rate_hz))
        )

        metadata = SimulationMetadata(
            simulation_id=request.simulation_id,
            reproducibility_hash=request.reproducibility_hash(),
            backend_name=self.backend_name,
            backend_version=self.BACKEND_VERSION,
            model_type=(
                f"Coupled 3-Phase {request.num_pi_sections}-Section Pi-Cascade "
                "(Trapezoidal + CDA)"
            ),
            is_validated_emt=False,
            operating_class=request.operating_class,
            fault_phases=list(request.fault_phases or ()),
            fault_location_km=(
                None if request.operating_class == OperatingClass.HEALTHY else request.fault_location_km
            ),
            fault_resistance_ohm=(
                None if request.operating_class == OperatingClass.HEALTHY else request.fault_resistance_ohm
            ),
            ground_resistance_ohm=(
                request.ground_resistance_ohm
                if request.operating_class == OperatingClass.LLG
                else None
            ),
            inception_angle_deg=request.inception_angle_deg,
            actual_inception_time_sec=actual_inception_time,
            sampling_rate_hz=request.sampling_rate_hz,
            duration_sec=request.duration_sec,
            pre_fault_duration_sec=request.pre_fault_duration_sec,
            num_samples=num_samples,
            channel_names=list(CHANNEL_NAMES),
            measurement_end=request.measurement_end,
            cable_parameters=request.cable,
            source_load_parameters=request.source_load,
            channel_stats=compute_channel_summaries(channels, pre_samples),
            assumptions=list(PYTHON_ASSUMPTIONS),
            limitations=list(PYTHON_LIMITATIONS),
            execution_time_ms=round(elapsed_ms, 3),
        )

        return SimulationResult(
            time_s=time_s,
            va=channels["Va"],
            vb=channels["Vb"],
            vc=channels["Vc"],
            ia=channels["Ia"],
            ib=channels["Ib"],
            ic=channels["Ic"],
            metadata=metadata,
        )

    @staticmethod
    def _solve_backward_euler_half(
        lu_fault: tuple[np.ndarray, np.ndarray],
        circuit: _CircuitMatrices,
        x_prev: np.ndarray,
        bu_target: np.ndarray,
        half_dt: float,
    ) -> np.ndarray:
        """Advance one half-step using Backward Euler with optional HIGH_R fixed-point."""
        base_rhs = circuit.m_mat @ x_prev + half_dt * bu_target
        x_next = linalg.lu_solve(lu_fault, base_rhs, check_finite=False)
        if circuit.high_r_nonlinear:
            for _ in range(3):
                nl_next = _high_r_nonlinear_residual(x_next, circuit)
                x_refined = linalg.lu_solve(
                    lu_fault, base_rhs - half_dt * nl_next, check_finite=False
                )
                if np.max(np.abs(x_refined - x_next)) < 1e-9:
                    return x_refined
                x_next = x_refined
        return x_next
