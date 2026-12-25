"""Surrogate networks, the regional parameter mapper and the parameter transform."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from common import BOUNDS, CONSTRAINT_MARGIN, EPSILON, INPUT

SC_LAYERS = [5, 128, 128, 128, 1]
SHARED_WIDTH = 30434
CELL_COUNT = 1131


def unit_to_physical(unit):
    """Map unit values to physical parameters while keeping Ws above Ds.

    Accepts NumPy arrays or Torch tensors whose last axis holds
    infilt, Dsmax, Ds, Ws and expt.
    """
    is_tensor = isinstance(unit, torch.Tensor)
    low, high = BOUNDS[:, 0].tolist(), BOUNDS[:, 1].tolist()
    infilt = low[0] + unit[..., 0] * (high[0] - low[0])
    dsmax = low[1] + unit[..., 1] * (high[1] - low[1])
    ds = low[2] + unit[..., 2] * (min(high[2], high[3] - CONSTRAINT_MARGIN) - low[2])
    if is_tensor:
        ws_floor = torch.clamp(ds + CONSTRAINT_MARGIN, min=low[3])
    else:
        ws_floor = np.maximum(ds + CONSTRAINT_MARGIN, low[3])
    ws = ws_floor + unit[..., 3] * (high[3] - ws_floor)
    expt = low[4] + unit[..., 4] * (high[4] - low[4])
    values = [infilt, dsmax, ds, ws, expt]
    return torch.stack(values, dim=-1) if is_tensor else np.stack(values, axis=-1)


def physical_to_unit(physical):
    """Invert unit_to_physical, clipped slightly inside the unit cube."""
    physical = np.asarray(physical, dtype=float)
    unit = np.empty_like(physical)
    for j in (0, 1, 4):
        unit[..., j] = (physical[..., j] - BOUNDS[j, 0]) / (BOUNDS[j, 1] - BOUNDS[j, 0])
    unit[..., 2] = (physical[..., 2] - BOUNDS[2, 0]) / (
        BOUNDS[3, 1] - CONSTRAINT_MARGIN - BOUNDS[2, 0]
    )
    ws_floor = np.maximum(BOUNDS[3, 0], physical[..., 2] + CONSTRAINT_MARGIN)
    unit[..., 3] = (physical[..., 3] - ws_floor) / (BOUNDS[3, 1] - ws_floor)
    return np.clip(unit, 1e-6, 1 - 1e-6)


def loss_from_log(log_loss):
    """Recover 1 - NSE from the scalar surrogate output."""
    return torch.clamp(torch.exp(torch.clamp(log_loss, -20.0, 30.0)) - EPSILON, min=0.0)


def load_checkpoint(source):
    """Load a checkpoint path, or return an already loaded checkpoint."""
    if isinstance(source, (str, Path)):
        return torch.load(source, map_location="cpu", weights_only=True)
    return source


class CompactBank(nn.Module):
    """Frozen S_C: one small network per grid cell that predicts log(1 - NSE + 1e-4)."""

    def __init__(self, checkpoint=INPUT / "models/SC_A3.pt"):
        super().__init__()
        data = load_checkpoint(checkpoint)
        self.cell_ids = np.asarray(data["cell_ids"], dtype=int)
        for name, value in data["model_state"].items():
            self.register_buffer(name, torch.as_tensor(value).float())
        for name in ("input_mean", "input_scale", "target_logj_mean", "target_logj_scale"):
            self.register_buffer(name, torch.as_tensor(data[name]).float())

    def forward(self, physical, indices):
        """Evaluate cells `indices` at parameters shaped [cells, 5] or [samples, cells, 5]."""
        indices = torch.as_tensor(indices, dtype=torch.long, device=physical.device)
        x = (physical - self.input_mean) / self.input_scale
        for layer in range(1, 5):
            weight = getattr(self, f"w{layer}")[indices]
            bias = getattr(self, f"b{layer}")[indices]
            if x.ndim == 2:
                x = torch.bmm(weight, x.unsqueeze(-1)).squeeze(-1) + bias
            else:
                x = torch.einsum("rci,coi->rco", x, weight) + bias[None]
            if layer < 4:
                x = nn.functional.silu(x)
        return x.squeeze(-1) * self.target_logj_scale[indices] + self.target_logj_mean[indices]


class TrainableBank(nn.Module):
    """Trainable S_C networks for a group of cells, evaluated in parallel."""

    def __init__(self, weights, biases):
        super().__init__()
        self.weights = nn.ParameterList([nn.Parameter(w) for w in weights])
        self.biases = nn.ParameterList([nn.Parameter(b) for b in biases])

    @classmethod
    def initialize(cls, cell_ids, seed):
        """Draw the initial weights of each cell from its own seed."""
        shapes = list(zip(SC_LAYERS[:-1], SC_LAYERS[1:]))
        weights = [torch.empty(len(cell_ids), out, size) for size, out in shapes]
        biases = [torch.empty(len(cell_ids), out) for _, out in shapes]
        with torch.no_grad():
            for k, cell in enumerate(cell_ids):
                torch.manual_seed(seed + int(cell))
                for layer, (size, out) in enumerate(shapes):
                    linear = nn.Linear(size, out)
                    weights[layer][k].copy_(linear.weight)
                    biases[layer][k].copy_(linear.bias)
        return cls(weights, biases)

    @classmethod
    def from_state(cls, state, indices):
        """Copy selected cells of a saved bank."""
        index = torch.as_tensor(indices, dtype=torch.long)
        return cls(
            [
                torch.as_tensor(state[f"w{layer}"]).index_select(0, index).clone()
                for layer in range(1, 5)
            ],
            [
                torch.as_tensor(state[f"b{layer}"]).index_select(0, index).clone()
                for layer in range(1, 5)
            ],
        )

    def forward(self, x):
        """Input [samples, 5] (shared by all cells) or [samples, cells, 5]; output [samples, cells]."""
        for layer, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            equation = "rf,gof->rgo" if x.ndim == 2 else "rgi,goi->rgo"
            x = torch.einsum(equation, x, weight) + bias[None]
            if layer < 3:
                x = nn.functional.silu(x)
        return x.squeeze(-1)

    def state(self):
        """Return the weights in the saved-bank layout."""
        values = {}
        for layer, (weight, bias) in enumerate(zip(self.weights, self.biases), start=1):
            values[f"w{layer}"] = weight.detach().cpu().clone()
            values[f"b{layer}"] = bias.detach().cpu().clone()
        return values


class SharedObjective(nn.Module):
    """Capacity control: one nonlinear network for all cells with one linear output per cell."""

    def __init__(self, checkpoint=None):
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(5, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, SHARED_WIDTH),
            nn.SiLU(),
        )
        self.readout = nn.Linear(SHARED_WIDTH, CELL_COUNT)
        self.register_buffer("input_mean", torch.zeros(5))
        self.register_buffer("input_scale", torch.ones(5))
        self.register_buffer("target_logj_mean", torch.zeros(CELL_COUNT))
        self.register_buffer("target_logj_scale", torch.ones(CELL_COUNT))
        self.cell_ids = np.arange(CELL_COUNT)
        if checkpoint is not None:
            data = load_checkpoint(checkpoint)
            self.load_state_dict(data["model_state"])
            self.cell_ids = np.asarray(data["cell_ids"], dtype=int)

    def standardized_all(self, x):
        """Standardized outputs of every cell for standardized inputs [samples, 5]."""
        return self.readout(self.features(x))

    def forward(self, physical, indices):
        """Evaluate cell `indices[i]` at parameter row `physical[i]`."""
        indices = torch.as_tensor(indices, dtype=torch.long, device=physical.device)
        features = self.features((physical - self.input_mean) / self.input_scale)
        y = (features * self.readout.weight[indices]).sum(-1) + self.readout.bias[indices]
        return y * self.target_logj_scale[indices] + self.target_logj_mean[indices]


class SequenceEmulator(nn.Module):
    """Universal LSTM surrogate of daily root-zone soil moisture (S_ref and S_ref-full).

    Each daily input has six dynamic quantities, nine static attributes and five
    parameters. The static part also sets the initial LSTM state.
    """

    def __init__(self, hidden=128, layers=1):
        super().__init__()
        self.hidden, self.layers = hidden, layers
        small = (hidden, layers) == (128, 1)
        projection = 64 if small else 192
        self.input_projection = nn.Linear(20, projection)
        self.lstm = nn.LSTM(projection, hidden, layers, batch_first=True)
        self.h0 = nn.Linear(14, hidden * layers)
        self.c0 = nn.Linear(14, hidden * layers)
        if small:
            self.head = nn.Linear(hidden, 1)
        else:
            self.head = nn.Sequential(
                nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 1)
            )

    def _initial_state(self, layer, context):
        state = torch.tanh(layer(context)).view(len(context), self.layers, self.hidden)
        return state.permute(1, 0, 2).contiguous()

    def forward(self, x):
        context = x[:, 0, 6:]
        state = (self._initial_state(self.h0, context), self._initial_state(self.c0, context))
        y, _ = self.lstm(torch.relu(self.input_projection(x)), state)
        return self.head(y).squeeze(-1)


class ReferenceObjective(nn.Module):
    """Frozen S_ref or S_ref-full, scored against SMAP over the calibration period.

    Returns log(1 - NSE + 1e-4), the same scalar as CompactBank.
    """

    def __init__(self, full=True):
        super().__init__()
        self.model = SequenceEmulator(384, 2) if full else SequenceEmulator(128, 1)
        checkpoint = load_checkpoint(INPUT / "models" / ("Sref_full.pt" if full else "Sref.pt"))
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval().requires_grad_(False)
        data = np.load(INPUT / "reference_inputs.npz")
        self.cell_ids = data["cell_id"].astype(int)
        for name in ("dynamic", "static", "target_mean", "target_scale"):
            self.register_buffer(name, torch.from_numpy(data[name].astype("float32")))
        observed = np.load(INPUT / "observations.npy")[: self.dynamic.shape[1]].T.copy()
        self.register_buffer("observation", torch.from_numpy(observed))
        self.register_buffer("variance", torch.from_numpy(observed.var(axis=1, ddof=0)))
        bounds = BOUNDS.astype("float32")
        self.register_buffer("lower", torch.from_numpy(bounds[:, 0].copy()))
        self.register_buffer("span", torch.from_numpy(np.diff(bounds, axis=1).ravel()))

    def forward(self, physical, indices):
        """Evaluate cell `indices[i]` at parameter row `physical[i]`."""
        indices = torch.as_tensor(indices, dtype=torch.long, device=physical.device)
        context = torch.cat([self.static[indices], (physical - self.lower) / self.span], dim=-1)
        dynamic = self.dynamic[indices]
        repeated = context[:, None, :].expand(-1, dynamic.shape[1], -1)
        simulated = self.model(torch.cat([dynamic, repeated], dim=-1))
        simulated = simulated * self.target_scale[indices, None] + self.target_mean[indices, None]
        error = ((simulated - self.observation[indices]) ** 2).mean(dim=1)
        return torch.log(error / self.variance[indices] + EPSILON)


class ParameterMapper(nn.Module):
    """Regional dPL network from nine static attributes to five VIC parameters.

    The main comparison applied the sigmoid to one output at a time. The result differs
    from the joint call only by rounding; by_column=True keeps those runs repeatable.
    """

    def __init__(self, by_column=False):
        super().__init__()
        self.by_column = by_column
        self.network = nn.Sequential(
            nn.Linear(9, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 5),
        )

    def forward(self, attributes):
        raw = self.network(attributes)
        if self.by_column:
            unit = torch.stack([torch.sigmoid(raw[:, j]) for j in range(5)], dim=1)
        else:
            unit = torch.sigmoid(raw)
        return unit_to_physical(unit)


def load_surrogate(name):
    """Load a frozen surrogate by its checkpoint name in input/models."""
    if name in ("Sref", "Sref_full"):
        model = ReferenceObjective(full=name == "Sref_full")
    elif name == "Shared_control":
        model = SharedObjective(INPUT / "models/Shared_control.pt")
    else:
        model = CompactBank(INPUT / f"models/{name}.pt")
    return model.eval().requires_grad_(False)
