from unittest.mock import patch

from eval import sindy_ground_truth as sgt


class _FakeCompletedProcess:
    def __init__(self, stdout, returncode=0, stderr=""):
        self.stdout = stdout
        self.returncode = returncode
        self.stderr = stderr


def test_run_octave_script_parses_key_value_stdout():
    fake_run = lambda *a, **k: _FakeCompletedProcess(
        "mu_x_coefficient=0.9998510054\nmu_x2_coefficient=-0.9998119298\nrecon_error=2.85e-03\n"
    )
    with patch.object(sgt, "REPO_UTILS_PATH", sgt.REPO_UTILS_PATH), patch(
        "subprocess.run", fake_run
    ), patch.object(sgt.Path, "exists", lambda self: True):
        values = sgt._run_octave_script("sindy_logistic_ground_truth.m")
    assert values["mu_x_coefficient"] == 0.9998510054
    assert values["mu_x2_coefficient"] == -0.9998119298


def test_run_octave_script_raises_on_nonzero_returncode():
    fake_run = lambda *a, **k: _FakeCompletedProcess("", returncode=1, stderr="octave: parse error")
    with patch("subprocess.run", fake_run), patch.object(sgt.Path, "exists", lambda self: True):
        try:
            sgt._run_octave_script("sindy_logistic_ground_truth.m")
        except sgt.GroundTruthError as e:
            assert "parse error" in str(e)
        else:
            raise AssertionError("expected GroundTruthError")


def test_run_octave_script_raises_when_repo_utils_missing():
    with patch.object(sgt.Path, "exists", lambda self: False):
        try:
            sgt._run_octave_script("sindy_logistic_ground_truth.m")
        except sgt.GroundTruthError as e:
            assert "does not exist" in str(e)
        else:
            raise AssertionError("expected GroundTruthError")


def test_compute_ground_truth_reuses_one_run_per_script():
    calls = []

    def fake_octave(script_name):
        calls.append(script_name)
        if "logistic" in script_name:
            return {"mu_x_coefficient": 0.9998, "mu_x2_coefficient": -0.9998}
        return {
            "dx_coefficient_of_y": 9.999,
            "dx_coefficient_of_x": -9.999,
            "dy_coefficient_of_xz": -1.0,
            "dz_coefficient_of_z": -2.667,
        }

    with patch.object(sgt, "_run_octave_script", fake_octave):
        result = sgt.compute_ground_truth()

    assert calls.count("sindy_logistic_ground_truth.m") == 1
    assert calls.count("sindy_lorenz_ground_truth.m") == 1
    assert result["logistic-map-mu-x-coefficient"] == 0.9998
    assert result["the-coefficient-of-z-in-the-recovered-dz"] == -2.667
