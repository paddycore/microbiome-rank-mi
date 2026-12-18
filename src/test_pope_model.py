"""Tests for the checkpoint guard in src/pope_model.py (run: pytest src/test_pope_model.py). No model is loaded."""
import pytest
import pope_model as pm

def test_mislabelled_epoch0_is_refused():
    with pytest.raises(ValueError, match="epoch105"):
        pm.check_checkpoint(pm.path("pretrained_dir") / "5head5layer_epoch0_disc")

def test_real_checkpoints_pass():
    for name in ("5head5layer_epoch105_disc", "5head5layer_epoch120_disc"):
        assert pm.check_checkpoint(pm.path("pretrained_dir") / name).name == name
    assert pm.check_checkpoint(pm.path("ensemble_dir") / "run1_epoch0_disc").name == "run1_epoch0_disc"
