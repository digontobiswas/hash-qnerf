"""Parameterized quantum circuit radiance head.

The whole batch of sampled points is pushed through the circuit in ONE
broadcast call. Evaluating points one at a time is ~44x slower and makes the
experiment grid infeasible; see scripts/calibrate.py.
"""
import pennylane as qml
import torch
import torch.nn as nn


class QuantumHead(nn.Module):
    """Amplitude embedding -> RY/CNOT layers -> parity readout -> (rgb, sigma).

    freeze_circuit=True holds the rotation angles at their initial random values.
    That is the control which asks whether the TRAINED circuit contributes
    anything beyond an arbitrary fixed unitary.
    """

    def __init__(self, n_qubits=8, depth=1, diff_method="backprop",
                 freeze_circuit=False):
        super().__init__()
        self.n_qubits = n_qubits
        self.depth = depth
        self.state_dim = 2 ** n_qubits
        self.diff_method = diff_method

        phi = torch.empty(depth, n_qubits).uniform_(-0.1, 0.1)
        self.phi = nn.Parameter(phi, requires_grad=not freeze_circuit)

        # Parity readout: a learnable linear combination of the per-qubit
        # Pauli-Z expectations, giving 3 colour channels and 1 density.
        self.readout = nn.Linear(n_qubits, 4)
        # Learnable per-channel output scaling (QNeRF's alpha_c).
        self.out_scale = nn.Parameter(torch.ones(4))

        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method=diff_method)
        def circuit(amps, phi):
            qml.AmplitudeEmbedding(amps, wires=range(n_qubits), normalize=False)
            for layer in range(depth):
                for q in range(n_qubits):
                    qml.RY(phi[layer, q], wires=q)
                for q in range(n_qubits - 1):
                    qml.CNOT(wires=[q, q + 1])
            return [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]

        self.circuit = circuit

    @property
    def n_circuit_params(self) -> int:
        return self.phi.numel()

    def forward(self, amps: torch.Tensor):
        """amps: (B, 2**n) unit-norm rows -> rgb (B,3) in [0,1], sigma (B,)."""
        expvals = self.circuit(amps, self.phi)
        if isinstance(expvals, (list, tuple)):
            expvals = torch.stack(expvals, dim=-1)
        expvals = expvals.to(amps.dtype)                      # (B, n)
        z = self.readout(expvals) * self.out_scale            # (B, 4)
        rgb = torch.sigmoid(z[..., :3])
        sigma = torch.nn.functional.softplus(z[..., 3])
        return rgb, sigma


class ClassicalHead(nn.Module):
    """Control head: same inputs, same outputs, no quantum circuit.

    NOTE on parameter matching. The PQC carries only depth*n_qubits angles
    (8 at n=8, depth=1) plus its readout -- about 44 scalars. No classical
    network on a 256-dimensional input can be built with 44 parameters, so
    "parameter-matched head" is not a well-posed control. We instead match the
    TOTAL model size (encoder included) and report both head sizes honestly.
    """

    def __init__(self, state_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, 4),
        )
        self.out_scale = nn.Parameter(torch.ones(4))

    def forward(self, amps: torch.Tensor):
        z = self.net(amps) * self.out_scale
        rgb = torch.sigmoid(z[..., :3])
        sigma = torch.nn.functional.softplus(z[..., 3])
        return rgb, sigma
