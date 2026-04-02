# core/neural_network.py
#
# Neural network controllers for robot behavior.
#
# Two architectures, selectable via config['neural_network']['type']:
#
#   'feedforward' (default):
#     Standard 2-layer feedforward network. No memory between timesteps.
#     h = activation(x @ W_xh + b_h)
#     o = activation(h @ W_ho + b_o)
#
#   'elman':
#     Elman recurrent neural network. Hidden state persists across timesteps.
#     h(t) = activation(x(t) @ W_xh + h(t-1) @ W_hh + b_h)
#     o(t) = activation(h(t) @ W_ho + b_o)
#
#     The recurrent connection (W_hh) allows the network to remember
#     previous inputs and actions. For example, after pushing the ball,
#     the network can "remember" it just made contact even though the
#     current sensor readings have changed.
#
#     Reference: Elman, J.L. (1990), "Finding Structure in Time",
#                Cognitive Science 14(2), 179-211
#
# Parameter counts (with 12 inputs, 4 hidden, 2 outputs):
#   Feedforward: 12×4 + 4 + 4×2 + 2 = 62 parameters
#   Elman RNN:   12×4 + 4×4 + 4 + 4×2 + 2 = 78 parameters (+16 for W_hh)

import numpy as np


# ────────────────────────────────────────────────────────────
#  Activation function registry
# ────────────────────────────────────────────────────────────

def _tanh(x):
    return np.tanh(x)

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

def _relu(x):
    return np.maximum(0.0, x)

def _identity(x):
    return x

ACTIVATIONS = {
    'tanh': _tanh,         # output: [-1, +1]
    'sigmoid': _sigmoid,   # output: [0, 1]
    'relu': _relu,         # output: [0, ∞)
    'identity': _identity, # output: (-∞, +∞)
}


def _get_activation(name: str, label: str):
    """Look up activation function by name, with clear error message."""
    if name not in ACTIVATIONS:
        raise ValueError(f"Unknown {label} activation: {name!r}. "
                         f"Available: {list(ACTIVATIONS.keys())}")
    return ACTIVATIONS[name]


# ────────────────────────────────────────────────────────────
#  Base configuration (shared by both architectures)
# ────────────────────────────────────────────────────────────

def _parse_nn_config(config: dict):
    """Extract common NN parameters from config dict."""
    num_ir = len(config['sensors']['angles'])
    num_vision = config.get('neural_network', {}).get('vision_inputs', 0)
    nn_cfg = config.get('neural_network', {})

    return {
        'input_size': num_ir + num_vision,
        'hidden_size': nn_cfg['hidden_size'],
        'output_size': nn_cfg['output_size'],
        'hidden_activation': _get_activation(
            nn_cfg.get('hidden_activation', 'tanh'), 'hidden'),
        'output_activation': _get_activation(
            nn_cfg.get('output_activation', 'tanh'), 'output'),
    }


# ════════════════════════════════════════════════════════════
#  Feedforward controller
# ════════════════════════════════════════════════════════════

class FeedforwardController:
    """
    Standard 2-layer feedforward neural network.

    Architecture:
      input (12) → hidden (4) → output (2)

    No memory between timesteps. Each forward() call is independent.
    """

    def __init__(self, config: dict):
        p = _parse_nn_config(config)
        self.input_size = p['input_size']
        self.hidden_size = p['hidden_size']
        self.output_size = p['output_size']
        self._hidden_activation = p['hidden_activation']
        self._output_activation = p['output_activation']

        # Weights (set by EA via set_weights)
        self.W_xh = np.zeros((self.input_size, self.hidden_size))
        self.b_h = np.zeros(self.hidden_size)
        self.W_ho = np.zeros((self.hidden_size, self.output_size))
        self.b_o = np.zeros(self.output_size)

    def forward(self, inputs: list) -> tuple:
        """Forward pass. Returns (left_wheel, right_wheel) clamped to [-1, 1]."""
        x = np.array(inputs)
        if x.shape[0] != self.input_size:
            raise ValueError(f"Expected {self.input_size} inputs, got {x.shape[0]}")

        hidden = self._hidden_activation(x @ self.W_xh + self.b_h)
        output = self._output_activation(hidden @ self.W_ho + self.b_o)

        left = float(np.clip(output[0], -1.0, 1.0))
        right = float(np.clip(output[1], -1.0, 1.0))
        return left, right

    def reset_state(self):
        """No-op for feedforward (no internal state to reset)."""
        pass

    def get_num_weights(self) -> int:
        """Total trainable parameters."""
        return (
            self.input_size * self.hidden_size +    # W_xh
            self.hidden_size +                       # b_h
            self.hidden_size * self.output_size +    # W_ho
            self.output_size                         # b_o
        )

    def set_weights(self, flat_weights: np.ndarray) -> None:
        """Unflatten weight vector into matrices."""
        flat_weights = np.array(flat_weights, dtype=float)
        expected = self.get_num_weights()
        if len(flat_weights) != expected:
            raise ValueError(f"Expected {expected} parameters, got {len(flat_weights)}")

        idx = 0
        size = self.input_size * self.hidden_size
        self.W_xh = flat_weights[idx:idx + size].reshape(self.input_size, self.hidden_size)
        idx += size

        self.b_h = flat_weights[idx:idx + self.hidden_size]
        idx += self.hidden_size

        size = self.hidden_size * self.output_size
        self.W_ho = flat_weights[idx:idx + size].reshape(self.hidden_size, self.output_size)
        idx += size

        self.b_o = flat_weights[idx:idx + self.output_size]


# ════════════════════════════════════════════════════════════
#  Elman RNN controller
# ════════════════════════════════════════════════════════════

class ElmanRNNController:
    """
    Elman recurrent neural network.

    Architecture:
      input (12) ──→ hidden (4) ──→ output (2)
                        ↑    │
                        └────┘
                     h(t-1) → h(t)

    The hidden state h(t-1) is fed back as additional input to the
    hidden layer at the next timestep. This gives the network memory.

    h(t) = activation(x(t) @ W_xh + h(t-1) @ W_hh + b_h)
    o(t) = activation(h(t) @ W_ho + b_o)

    Extra parameters vs feedforward: hidden_size × hidden_size (W_hh)

    Reference: Elman, J.L. (1990), "Finding Structure in Time",
               Cognitive Science 14(2), 179-211
    """

    def __init__(self, config: dict):
        p = _parse_nn_config(config)
        self.input_size = p['input_size']
        self.hidden_size = p['hidden_size']
        self.output_size = p['output_size']
        self._hidden_activation = p['hidden_activation']
        self._output_activation = p['output_activation']

        # Weights (set by EA via set_weights)
        self.W_xh = np.zeros((self.input_size, self.hidden_size))    # input → hidden
        self.W_hh = np.zeros((self.hidden_size, self.hidden_size))   # hidden → hidden (recurrence)
        self.b_h = np.zeros(self.hidden_size)
        self.W_ho = np.zeros((self.hidden_size, self.output_size))   # hidden → output
        self.b_o = np.zeros(self.output_size)

        # Hidden state (persists across forward calls, reset between trials)
        self._h = np.zeros(self.hidden_size)

    def forward(self, inputs: list) -> tuple:
        """
        Recurrent forward pass.
        
        Uses hidden state from previous call (h(t-1)).
        Updates hidden state for next call (h(t)).
        Returns (left_wheel, right_wheel) clamped to [-1, 1].
        """
        x = np.array(inputs)
        if x.shape[0] != self.input_size:
            raise ValueError(f"Expected {self.input_size} inputs, got {x.shape[0]}")

        # h(t) = activation(x @ W_xh + h(t-1) @ W_hh + b_h)
        self._h = self._hidden_activation(
            x @ self.W_xh + self._h @ self.W_hh + self.b_h
        )

        # o(t) = activation(h(t) @ W_ho + b_o)
        output = self._output_activation(self._h @ self.W_ho + self.b_o)

        left = float(np.clip(output[0], -1.0, 1.0))
        right = float(np.clip(output[1], -1.0, 1.0))
        return left, right

    def reset_state(self):
        """Reset hidden state to zeros. Call between trials/episodes."""
        self._h = np.zeros(self.hidden_size)

    def get_num_weights(self) -> int:
        """Total trainable parameters (includes recurrent weights)."""
        return (
            self.input_size * self.hidden_size +    # W_xh
            self.hidden_size * self.hidden_size +    # W_hh (recurrence)
            self.hidden_size +                       # b_h
            self.hidden_size * self.output_size +    # W_ho
            self.output_size                         # b_o
        )

    def set_weights(self, flat_weights: np.ndarray) -> None:
        """Unflatten weight vector into matrices (including recurrent)."""
        flat_weights = np.array(flat_weights, dtype=float)
        expected = self.get_num_weights()
        if len(flat_weights) != expected:
            raise ValueError(f"Expected {expected} parameters, got {len(flat_weights)}")

        idx = 0
        size = self.input_size * self.hidden_size
        self.W_xh = flat_weights[idx:idx + size].reshape(self.input_size, self.hidden_size)
        idx += size

        size = self.hidden_size * self.hidden_size
        self.W_hh = flat_weights[idx:idx + size].reshape(self.hidden_size, self.hidden_size)
        idx += size

        self.b_h = flat_weights[idx:idx + self.hidden_size]
        idx += self.hidden_size

        size = self.hidden_size * self.output_size
        self.W_ho = flat_weights[idx:idx + size].reshape(self.hidden_size, self.output_size)
        idx += size

        self.b_o = flat_weights[idx:idx + self.output_size]


# ════════════════════════════════════════════════════════════
#  Factory function
# ════════════════════════════════════════════════════════════

def NeuralNetworkController(config: dict):
    """
    Create the appropriate controller based on config.

    config['neural_network']['type']:
      'feedforward' (default) → FeedforwardController
      'elman'                 → ElmanRNNController
    """
    nn_type = config.get('neural_network', {}).get('type', 'feedforward')

    if nn_type == 'feedforward':
        return FeedforwardController(config)
    elif nn_type == 'elman':
        return ElmanRNNController(config)
    else:
        raise ValueError(f"Unknown neural network type: {nn_type!r}. "
                         f"Available: 'feedforward', 'elman'")