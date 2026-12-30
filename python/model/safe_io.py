"""Safe loading and saving for model checkpoints and self-play training data.

Nothing in this module ever loads a file with ``weights_only=False``. Model
weights are read with ``torch.load(..., weights_only=True)``, and self-play
data is stored as a dictionary of plain tensors, strings and ints, which can
be loaded the same way.

Legacy ``selfplay.pt`` files held a pickled list of ``(state, policy, outcome)``
tuples where the policy was a NumPy array. NumPy objects are not allowed by
PyTorch's safe unpickler, so those files cannot be loaded with
``weights_only=True``. They are deliberately rejected with an explanatory
error instead of being loaded with pickle; re-run self-play to regenerate the
data in the safe format.
"""

from __future__ import annotations

import os

import torch

SELFPLAY_FORMAT = "chess-rl-selfplay"
SELFPLAY_FORMAT_VERSION = 2

_BOARD_SHAPE = (18, 8, 8)
_POLICY_SIZE = 4096


class CheckpointFormatError(ValueError):
    """Raised when a checkpoint or self-play file is unsafe, legacy or invalid."""


def load_model_checkpoint(path, map_location="cpu"):
    """Load a model ``state_dict`` with ``weights_only=True``.

    Args:
        path: Path to a ``.pt`` file written by ``torch.save(net.state_dict(), ...)``.
        map_location: Device mapping passed to ``torch.load``.

    Returns:
        The state dict (a non-empty mapping of parameter names to tensors).

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        CheckpointFormatError: If the file cannot be loaded safely or is not a
            state dict of tensors.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model checkpoint not found: {path}")
    try:
        state = torch.load(path, map_location=map_location, weights_only=True)
    except Exception as exc:
        raise CheckpointFormatError(
            f"Could not safely load model weights from {path!r} "
            f"({type(exc).__name__}: {exc}). Only plain state_dict files of tensors "
            "are loaded (weights_only=True); pickled objects are never executed. "
            "If this is an older or untrusted checkpoint, regenerate it with the "
            "current training script (`python python/train/train.py`)."
        ) from exc
    if not isinstance(state, dict) or not state:
        raise CheckpointFormatError(
            f"{path!r} is not a model state_dict (expected a non-empty mapping of "
            "parameter names to tensors)."
        )
    if not all(
        isinstance(key, str) and isinstance(value, torch.Tensor)
        for key, value in state.items()
    ):
        raise CheckpointFormatError(
            f"{path!r} is not a model state_dict of tensors; it contains non-tensor "
            "or non-string entries."
        )
    return state


def save_selfplay_data(path, examples):
    """Save self-play examples in the safe tensor format (version 2).

    Args:
        path: Destination ``.pt`` path.
        examples: Sequence of ``(state, policy, outcome)`` tuples as produced by
            ``selfplay.selfplay``: ``state`` has shape ``(1, 18, 8, 8)`` (or
            ``(18, 8, 8)``), ``policy`` is a length-4096 probability vector
            (NumPy array or tensor) and ``outcome`` is a scalar in ``[-1, 1]``.

    Raises:
        ValueError: If there are no examples or an example is malformed.
    """
    try:
        example_list = list(examples)
    except TypeError as exc:
        raise ValueError(
            "examples must be a sequence of (state, policy, outcome) tuples"
        ) from exc
    if not example_list:
        raise ValueError("No self-play examples to save")

    states = []
    policies = []
    outcomes = []
    for index, example in enumerate(example_list):
        if not isinstance(example, (tuple, list)) or len(example) != 3:
            raise ValueError(
                f"Example {index} must be a (state, policy, outcome) tuple"
            )
        state, policy, outcome = example
        try:
            state_tensor = torch.as_tensor(state).detach().cpu().to(torch.float32)
            policy_tensor = torch.as_tensor(policy).detach().cpu().to(torch.float32)
            outcome_tensor = torch.as_tensor(outcome).detach().cpu().to(torch.float32)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError(
                f"Example {index} could not be converted to tensors: {exc}"
            ) from exc

        if state_tensor.dim() == 3:
            state_tensor = state_tensor.unsqueeze(0)
        if state_tensor.dim() != 4 or tuple(state_tensor.shape[1:]) != _BOARD_SHAPE:
            raise ValueError(
                f"Example {index}: state must have shape (1, 18, 8, 8), "
                f"got {tuple(state_tensor.shape)}"
            )
        if policy_tensor.numel() != _POLICY_SIZE:
            raise ValueError(
                f"Example {index}: policy must contain {_POLICY_SIZE} values, "
                f"got {policy_tensor.numel()}"
            )
        if outcome_tensor.numel() != 1:
            raise ValueError(
                f"Example {index}: outcome must be a scalar, "
                f"got {outcome_tensor.numel()} values"
            )

        state_tensor = state_tensor.contiguous()
        policy_tensor = policy_tensor.reshape(-1).contiguous()
        outcome_tensor = outcome_tensor.reshape(())
        for name, tensor in (
            ("state", state_tensor),
            ("policy", policy_tensor),
            ("outcome", outcome_tensor),
        ):
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"Example {index}: {name} contains non-finite values")

        states.append(state_tensor)
        policies.append(policy_tensor)
        outcomes.append(outcome_tensor)

    payload = {
        "format": SELFPLAY_FORMAT,
        "format_version": SELFPLAY_FORMAT_VERSION,
        "states": torch.cat(states, dim=0).contiguous(),
        "policies": torch.stack(policies, dim=0).contiguous(),
        "outcomes": torch.stack(outcomes, dim=0).contiguous(),
    }

    directory = os.path.dirname(os.fspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    # The payload contains only tensors, strings and ints, so it loads back
    # with torch.load(..., weights_only=True) on PyTorch >= 2.6.
    torch.save(payload, path)


def load_selfplay_data(path):
    """Load self-play training data written by :func:`save_selfplay_data`.

    The file is read with ``torch.load(..., weights_only=True)``; no pickle
    payload is executed.

    Args:
        path: Path to ``selfplay.pt`` in the safe tensor format (version 2).

    Returns:
        ``{"states": (N, 18, 8, 8), "policies": (N, 4096), "outcomes": (N,)}``
        as contiguous float32 CPU tensors.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        CheckpointFormatError: If the file is a legacy pickled self-play file,
            another format, unsupported version, or structurally invalid.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Training data not found at {path}")

    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise CheckpointFormatError(
            f"Could not safely load self-play training data from {path!r} "
            f"({type(exc).__name__}: {exc}). Only the safe tensor format (plain "
            "tensors, loaded with weights_only=True) is supported. Legacy "
            "selfplay.pt files store a pickled list containing NumPy arrays and "
            "are deliberately never loaded with pickle; regenerate the data by "
            "re-running `python python/train/selfplay.py`, then retry training."
        ) from exc

    if not isinstance(payload, dict) or payload.get("format") != SELFPLAY_FORMAT:
        found = payload.get("format") if isinstance(payload, dict) else type(payload).__name__
        raise CheckpointFormatError(
            f"{path!r} is not a {SELFPLAY_FORMAT!r} data file (found {found!r}). "
            "Legacy self-play data is not loaded; regenerate it with "
            "`python python/train/selfplay.py`."
        )
    version = payload.get("format_version")
    if (
        not isinstance(version, int)
        or isinstance(version, bool)
        or version != SELFPLAY_FORMAT_VERSION
    ):
        raise CheckpointFormatError(
            f"{path!r} uses self-play data format version {version!r}; this version "
            f"of the code reads version {SELFPLAY_FORMAT_VERSION}. Regenerate the data "
            "with `python python/train/selfplay.py`."
        )

    tensors = {}
    for name in ("states", "policies", "outcomes"):
        value = payload.get(name)
        if not isinstance(value, torch.Tensor):
            raise CheckpointFormatError(
                f"{path!r}: field {name!r} is missing or is not a tensor"
            )
        if not value.is_floating_point():
            raise CheckpointFormatError(
                f"{path!r}: field {name!r} must be a floating-point tensor, "
                f"got {value.dtype}"
            )
        tensors[name] = value.detach().cpu().to(torch.float32).contiguous()

    states = tensors["states"]
    policies = tensors["policies"]
    outcomes = tensors["outcomes"]

    if states.dim() != 4 or tuple(states.shape[1:]) != _BOARD_SHAPE:
        raise CheckpointFormatError(
            f"{path!r}: states must have shape (N, 18, 8, 8), got {tuple(states.shape)}"
        )
    count = states.shape[0]
    if count == 0:
        raise CheckpointFormatError(f"{path!r} contains no training examples")
    if policies.shape != (count, _POLICY_SIZE):
        raise CheckpointFormatError(
            f"{path!r}: policies must have shape ({count}, {_POLICY_SIZE}), "
            f"got {tuple(policies.shape)}"
        )
    if outcomes.shape != (count,):
        raise CheckpointFormatError(
            f"{path!r}: outcomes must have shape ({count},), got {tuple(outcomes.shape)}"
        )
    for name, tensor in (
        ("states", states),
        ("policies", policies),
        ("outcomes", outcomes),
    ):
        if not bool(torch.isfinite(tensor).all()):
            raise CheckpointFormatError(
                f"{path!r}: non-finite values in {name!r}; the data is corrupt"
            )

    return {"states": states, "policies": policies, "outcomes": outcomes}
