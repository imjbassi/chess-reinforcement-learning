"""Tests for safe model-checkpoint and self-play data I/O."""
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from model.model import ChessNet
from model.safe_io import (
    SELFPLAY_FORMAT,
    SELFPLAY_FORMAT_VERSION,
    CheckpointFormatError,
    load_model_checkpoint,
    load_selfplay_data,
    save_selfplay_data,
)
from python_chess import SimpleChessBoard, encode_simple_board


def _write_marker(path):
    """Module-level payload used to prove that loading never unpickles."""
    Path(path).write_text("pickle executed", encoding="utf-8")


class _Exploit:
    """Object whose pickle payload would write a marker file if unpickled."""

    def __init__(self, marker):
        self.marker = str(marker)

    def __reduce__(self):
        return (_write_marker, (self.marker,))


def _make_examples(count=3):
    state = encode_simple_board(SimpleChessBoard())
    examples = []
    for i in range(count):
        policy = torch.zeros(4096, dtype=torch.float32)
        policy[(i * 117 + 7) % 4096] = 1.0
        examples.append((state.clone(), policy.numpy(), float(i) - 1.0))
    return examples


def _valid_payload(count=2):
    state = encode_simple_board(SimpleChessBoard())
    return {
        "format": SELFPLAY_FORMAT,
        "format_version": SELFPLAY_FORMAT_VERSION,
        "states": state.repeat(count, 1, 1, 1),
        "policies": torch.zeros(count, 4096),
        "outcomes": torch.zeros(count),
    }


def test_selfplay_roundtrip_uses_safe_tensor_payload(tmp_path):
    path = tmp_path / "selfplay.pt"
    examples = _make_examples()
    # Accept any iterable of examples, like the self-play generator list.
    save_selfplay_data(str(path), iter(examples))

    # The archive contains no globals outside PyTorch's safe allow-list, so it
    # can be loaded with weights_only=True.
    assert torch.serialization.get_unsafe_globals_in_checkpoint(str(path)) == []
    payload = torch.load(str(path), map_location="cpu", weights_only=True)
    assert payload["format"] == SELFPLAY_FORMAT
    assert payload["format_version"] == SELFPLAY_FORMAT_VERSION
    assert set(payload) == {"format", "format_version", "states", "policies", "outcomes"}
    for key in ("states", "policies", "outcomes"):
        assert isinstance(payload[key], torch.Tensor)

    loaded = load_selfplay_data(str(path))
    assert loaded["states"].shape == (3, 18, 8, 8)
    assert loaded["policies"].shape == (3, 4096)
    assert loaded["outcomes"].shape == (3,)
    assert loaded["states"].dtype == torch.float32
    assert loaded["policies"].dtype == torch.float32
    assert loaded["outcomes"].dtype == torch.float32
    torch.testing.assert_close(
        loaded["states"], torch.cat([example[0] for example in examples], dim=0)
    )
    torch.testing.assert_close(
        loaded["policies"],
        torch.stack([torch.from_numpy(example[1]) for example in examples]),
    )
    torch.testing.assert_close(
        loaded["outcomes"], torch.tensor([example[2] for example in examples])
    )


def test_legacy_numpy_list_payload_is_rejected(tmp_path):
    """The old on-disk shape (list of tuples with NumPy policies) is unsafe."""
    path = tmp_path / "selfplay.pt"
    torch.save(_make_examples(2), str(path))

    with pytest.raises(CheckpointFormatError, match="Legacy selfplay.pt"):
        load_selfplay_data(str(path))


def test_pickled_selfplay_data_is_rejected_without_executing(tmp_path):
    marker = tmp_path / "executed.txt"
    path = tmp_path / "selfplay.pt"
    state = encode_simple_board(SimpleChessBoard())
    legacy = [(state, torch.zeros(4096).numpy(), 0.5), _Exploit(marker)]
    torch.save(legacy, str(path))

    with pytest.raises(CheckpointFormatError):
        load_selfplay_data(str(path))
    assert not marker.exists()


def test_unsupported_payload_is_rejected(tmp_path):
    path = tmp_path / "selfplay.pt"
    torch.save([torch.zeros(1, 18, 8, 8)], str(path))

    with pytest.raises(CheckpointFormatError, match="is not a 'chess-rl-selfplay' data file"):
        load_selfplay_data(str(path))


def test_unsupported_version_is_rejected(tmp_path):
    payload = _valid_payload()
    payload["format_version"] = SELFPLAY_FORMAT_VERSION + 1
    path = tmp_path / "selfplay.pt"
    torch.save(payload, str(path))

    with pytest.raises(CheckpointFormatError, match="format version"):
        load_selfplay_data(str(path))


def test_non_tensor_selfplay_fields_are_rejected(tmp_path):
    payload = _valid_payload()
    payload["outcomes"] = [0.0, 0.0]
    path = tmp_path / "selfplay.pt"
    torch.save(payload, str(path))

    with pytest.raises(CheckpointFormatError, match="missing or is not a tensor"):
        load_selfplay_data(str(path))


@pytest.mark.parametrize(
    "mutate, match",
    [
        (
            lambda payload: payload.update(policies=torch.zeros(2, 4095)),
            "policies must have shape",
        ),
        (
            lambda payload: payload.update(states=torch.zeros(2, 17, 8, 8)),
            "states must have shape",
        ),
        (
            lambda payload: payload.update(outcomes=torch.zeros(1)),
            "outcomes must have shape",
        ),
        (
            lambda payload: payload.update(
                states=torch.zeros(0, 18, 8, 8),
                policies=torch.zeros(0, 4096),
                outcomes=torch.zeros(0),
            ),
            "contains no training examples",
        ),
        (
            lambda payload: payload.update(policies=torch.full((2, 4096), float("nan"))),
            "non-finite",
        ),
        (
            lambda payload: payload.update(policies=torch.zeros(2, 4096, dtype=torch.int64)),
            "floating-point",
        ),
    ],
)
def test_invalid_selfplay_payloads_are_rejected(tmp_path, mutate, match):
    payload = _valid_payload()
    mutate(payload)
    path = tmp_path / "bad.pt"
    torch.save(payload, str(path))

    with pytest.raises(CheckpointFormatError, match=match):
        load_selfplay_data(str(path))


def test_corrupt_selfplay_file_is_rejected(tmp_path):
    path = tmp_path / "selfplay.pt"
    path.write_bytes(b"not a torch checkpoint")

    with pytest.raises(CheckpointFormatError, match="Could not safely load self-play training data"):
        load_selfplay_data(str(path))


def test_missing_selfplay_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_selfplay_data(str(tmp_path / "missing.pt"))


def test_save_rejects_empty_and_malformed_examples(tmp_path):
    path = tmp_path / "selfplay.pt"
    state = encode_simple_board(SimpleChessBoard())
    good_policy = torch.zeros(4096)

    with pytest.raises(ValueError, match="No self-play examples"):
        save_selfplay_data(str(path), [])
    with pytest.raises(ValueError, match=r"must be a \(state, policy, outcome\) tuple"):
        save_selfplay_data(str(path), [(state,)])
    with pytest.raises(ValueError, match="policy must contain 4096 values"):
        save_selfplay_data(str(path), [(state, torch.zeros(10), 0.0)])
    with pytest.raises(ValueError, match="state must have shape"):
        save_selfplay_data(str(path), [(torch.zeros(1, 17, 8, 8), good_policy, 0.0)])
    with pytest.raises(ValueError, match="outcome must be a scalar"):
        save_selfplay_data(str(path), [(state, good_policy, torch.zeros(2))])
    with pytest.raises(ValueError, match="non-finite"):
        save_selfplay_data(
            str(path), [(state, torch.full((4096,), float("nan")), 0.0)]
        )
    assert not path.exists()


def test_model_checkpoint_roundtrip_is_weights_only_safe(tmp_path):
    path = tmp_path / "model_latest.pt"
    net = ChessNet()
    torch.save(net.state_dict(), str(path))

    assert torch.serialization.get_unsafe_globals_in_checkpoint(str(path)) == []
    state = load_model_checkpoint(str(path), map_location="cpu")
    assert set(state) == set(net.state_dict())

    restored = ChessNet()
    restored.load_state_dict(state)
    for name, value in net.state_dict().items():
        torch.testing.assert_close(state[name], value)

    net.eval()
    restored.eval()
    board = encode_simple_board(SimpleChessBoard())
    with torch.no_grad():
        policy_a, value_a = net(board)
        policy_b, value_b = restored(board)
    torch.testing.assert_close(policy_a, policy_b)
    torch.testing.assert_close(value_a, value_b)


def test_pickled_model_checkpoint_is_rejected_without_executing(tmp_path):
    marker = tmp_path / "executed.txt"
    path = tmp_path / "model_latest.pt"
    torch.save({"weight": _Exploit(marker)}, str(path))

    with pytest.raises(CheckpointFormatError, match="Could not safely load model weights"):
        load_model_checkpoint(str(path), map_location="cpu")
    assert not marker.exists()


@pytest.mark.parametrize(
    "payload",
    [[torch.zeros(2)], {"weight": 1}, {}],
)
def test_model_checkpoint_must_be_tensor_state_dict(tmp_path, payload):
    path = tmp_path / "bad.pt"
    torch.save(payload, str(path))

    with pytest.raises(CheckpointFormatError, match="not a model state_dict"):
        load_model_checkpoint(str(path), map_location="cpu")


def test_missing_model_checkpoint_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model_checkpoint(str(tmp_path / "missing.pt"), map_location="cpu")
