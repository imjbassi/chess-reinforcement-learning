"""End-to-end checks that training loads only safe self-play data and checkpoints."""
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from model.safe_io import CheckpointFormatError, save_selfplay_data
from python_chess import SimpleChessBoard, encode_simple_board


def _write_marker(path):
    Path(path).write_text("pickle executed", encoding="utf-8")


class _Exploit:
    def __init__(self, marker):
        self.marker = str(marker)

    def __reduce__(self):
        return (_write_marker, (self.marker,))


def _examples(count=3):
    state = encode_simple_board(SimpleChessBoard())
    examples = []
    for i in range(count):
        policy = torch.zeros(4096, dtype=torch.float32)
        policy[(i * 53 + 11) % 4096] = 1.0
        examples.append((state.clone(), policy.numpy(), float(i) - 1.0))
    return examples


def test_train_loads_safe_selfplay_data_and_writes_plain_checkpoints(tmp_path, monkeypatch):
    from train import train

    monkeypatch.chdir(tmp_path)
    data_path = tmp_path / "selfplay.pt"
    save_selfplay_data(str(data_path), _examples())

    train(batch_size=2, epochs=1, lr=1e-3, resume=False, data_path=str(data_path))

    assert (tmp_path / "model_latest.pt").exists()
    assert (tmp_path / "model_best.pt").exists()
    assert (tmp_path / "training_log.csv").exists()
    # Checkpoints are plain state dicts, readable with weights_only=True.
    assert torch.serialization.get_unsafe_globals_in_checkpoint(
        str(tmp_path / "model_latest.pt")
    ) == []
    state = torch.load(
        str(tmp_path / "model_latest.pt"), map_location="cpu", weights_only=True
    )
    assert isinstance(state, dict)
    assert state and all(isinstance(value, torch.Tensor) for value in state.values())


def test_train_rejects_legacy_pickled_selfplay_data(tmp_path, monkeypatch):
    from train import train

    monkeypatch.chdir(tmp_path)
    # Old on-disk shape: a pickled list of tuples whose policies are NumPy arrays.
    torch.save(_examples(), str(tmp_path / "selfplay.pt"))

    with pytest.raises(CheckpointFormatError, match="Legacy selfplay.pt"):
        train(epochs=1, resume=False, data_path=str(tmp_path / "selfplay.pt"))

    assert not (tmp_path / "model_latest.pt").exists()


def test_train_resume_rejects_pickled_model_checkpoint(tmp_path, monkeypatch):
    from train import train

    monkeypatch.chdir(tmp_path)
    marker = tmp_path / "executed.txt"
    save_selfplay_data(str(tmp_path / "selfplay.pt"), _examples())
    torch.save({"weight": _Exploit(marker)}, str(tmp_path / "model_latest.pt"))

    with pytest.raises(CheckpointFormatError, match="Could not safely load model weights"):
        train(epochs=1, resume=True, data_path=str(tmp_path / "selfplay.pt"))

    assert not marker.exists()
    assert not (tmp_path / "training_log.csv").exists()
