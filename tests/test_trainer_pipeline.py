"""Each dedicated trainer trains on ITS noise, whatever `stochastic_degradations` says.

Regression of 2026-11-24: the configuration overrode every subclass, so M2
(nnUNetTrainerDriftMu0) trained on distal_omission r2 p0.3 instead of boundary_drift mu=0.
nnU-Net is not needed: a stub base class stands in for nnUNetTrainer.
"""
import importlib.util
import sys
import types

import pytest


@pytest.fixture(scope="module")
def trainers():
    class _Base:
        def __init__(self, *a, **k):
            pass

        def print_to_log_file(self, *a, **k):
            pass

    mods = {"nnunetv2": types.ModuleType("nnunetv2"),
            "nnunetv2.training": types.ModuleType("nnunetv2.training"),
            "nnunetv2.training.nnUNetTrainer": types.ModuleType("nnunetv2.training.nnUNetTrainer"),
            "nnunetv2.training.nnUNetTrainer.nnUNetTrainer":
                types.ModuleType("nnunetv2.training.nnUNetTrainer.nnUNetTrainer")}
    mods["nnunetv2.training.nnUNetTrainer.nnUNetTrainer"].nnUNetTrainer = _Base
    saved = {k: sys.modules.get(k) for k in mods}
    sys.modules.update(mods)
    spec = importlib.util.spec_from_file_location("trainers_under_test",
                                                  "nnunet_trainers/nnUNetTrainerDegraded.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    yield mod
    for k, v in saved.items():
        if v is None:
            sys.modules.pop(k, None)
        else:
            sys.modules[k] = v


def pipeline(cls):
    return cls({}, "3d_fullres", 0, {}, device=None).degradation_pipeline


def test_true_m2_trains_on_drift_not_on_the_config_noise(trainers):
    # configs/experiment_config.yaml sets stochastic_degradations: distal_omission r2 p0.3
    for name in ("nnUNetTrainerDriftMu0Fixed", "nnUNetTrainerDriftMu0Fixed_s1",
                 "nnUNetTrainerDriftMu0Fixed_s2"):
        p = pipeline(getattr(trainers, name))
        assert p == [{"family": "boundary_drift", "r": 1, "p": 0.5, "mu": 0.0}], (name, p)


def test_legacy_m2_names_refuse_to_train(trainers):
    # their checkpoints were trained on omission; resuming them would switch the noise
    for name in ("nnUNetTrainerDriftMu0", "nnUNetTrainerDriftMu0_s1", "nnUNetTrainerDriftMu0_s2"):
        with pytest.raises(RuntimeError, match="legacy"):
            pipeline(getattr(trainers, name))


def test_m1_unchanged(trainers):
    for name in ("nnUNetTrainerDegradedOmissionOnly", "nnUNetTrainerDegradedOmissionOnly_s1"):
        assert pipeline(getattr(trainers, name)) == [{"family": "distal_omission", "r": 2, "p": 0.3}]


def test_generic_trainer_still_reads_the_config(trainers):
    assert pipeline(trainers.nnUNetTrainerDegraded) == [{"family": "distal_omission", "r": 2, "p": 0.3}]


def test_dose_trainers_carry_their_mu(trainers):
    for tag, mu in trainers.DOSE_MUS.items():
        cls = getattr(trainers, f"nnUNetTrainerDoseDriftMu{tag}")
        assert pipeline(cls) == [{"family": "boundary_drift", "r": 1, "p": 0.5, "mu": mu}], tag
