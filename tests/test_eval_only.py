import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

from phyq.models import build_model
from scripts.eval_only import evaluate_checkpoint


class MockWindows(Dataset):
    def __init__(self):
        self.x = torch.randn(8, 1, 2048)
        self.labels = np.asarray([0, 1] * 4, dtype=np.int64)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.x[i], int(self.labels[i])


def test_eval_only_checkpoint_round_trip_on_mock_data(tmp_path):
    cfg = {"device": "cpu", "data": {"name": "mock", "window": 2048},
           "model": {"name": "wdcnn"},
           "eval": {"batch_size": 4, "noise_seed": 701, "noise_types": ["sas1.5"],
                    "snr_modes": ["relative"], "snrs": [-6], "snr_convention": "gsnr",
                    "report_nonfinite": True}}
    model = build_model(cfg["model"], 1, 2, 2048)
    checkpoint = tmp_path / "model.pt"
    torch.save(model.state_dict(), checkpoint)
    data = SimpleNamespace(n_channels=1, class_names=("normal", "fault"),
                           ref_power=torch.tensor([1.0]), test=MockWindows(), fs=12000.0)
    output = tmp_path / "metrics_extra_mock.json"
    result = evaluate_checkpoint(cfg, data, checkpoint, output, "mock", seed=0,
                                 device=torch.device("cpu"))
    assert output.is_file()
    saved = json.loads(output.read_text())
    assert saved["_eval_only"]["tag"] == "mock"
    assert "sas1.5" in saved["noise"]
    assert saved["achieved_gsnr"]["sas1.5"]["relative"]["-6"] == pytest.approx(-6, abs=0.05)
    assert saved["nonfinite_output"]["noise_aggregate"]["denominator"] == 8
    with pytest.raises(FileExistsError):
        evaluate_checkpoint(cfg, data, checkpoint, output, "mock", device=torch.device("cpu"))
