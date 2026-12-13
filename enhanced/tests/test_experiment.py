import json
import pytest

from enhanced.experiment import atomic_json, decode_point, register

def test_log_and_linear_search_endpoints():
    assert decode_point([0, 0, 0]) == pytest.approx(
        {"learning_rate": 1e-5, "dropout": 0, "weight_decay": 1e-7})
    assert decode_point([1, 1, 1]) == pytest.approx(
        {"learning_rate": 1e-2, "dropout": .5, "weight_decay": 1e-2})
    with pytest.raises(ValueError):
        decode_point([1.1, 0, 0])

def test_resume_rejects_protocol_change(tmp_path):
    manifest = {"seeds": [42, 137, 271]}
    digest = register(tmp_path, manifest)
    assert digest == register(tmp_path, manifest)
    assert json.loads((tmp_path / "protocol.json").read_text())["sha256"] == digest
    with pytest.raises(ValueError, match="different protocol"):
        register(tmp_path, {"seeds": [137]})

def test_atomic_json_rejects_nonfinite_and_retains_valid_file(tmp_path):
    path = tmp_path / "record.json"
    atomic_json(path, {"score": 0.7})
    with pytest.raises(ValueError):
        atomic_json(path, {"score": float("nan")})
    assert json.loads(path.read_text()) == {"score": 0.7}
