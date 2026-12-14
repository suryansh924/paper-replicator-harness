import pytest

from harness import challenge

_HONEST = """
import json
import numpy as np

t, x, y, z = np.loadtxt("data.csv", delimiter=",", skiprows=1).T
X = np.column_stack([x, y, z])
dX = np.gradient(X, t[1] - t[0], axis=0)[2:-2]
x, y, z = x[2:-2], y[2:-2], z[2:-2]
Theta = np.column_stack([np.ones_like(x), x, y, z, x*x, x*y, x*z, y*y, y*z, z*z])
out = []
for k in range(3):
    keep = np.ones(Theta.shape[1], bool)
    for _ in range(10):
        xi = np.zeros(Theta.shape[1])
        xi[keep] = np.linalg.lstsq(Theta[:, keep], dX[:, k], rcond=None)[0]
        keep = np.abs(xi) > 0.5
    out.append(xi)
column, term = {PICK}
json.dump({"candidate_result": float(out[column][term])}, open("candidate.json", "w"))
"""
_PICKS = {"dx-x": "(0, 1)", "dx-y": "(0, 2)", "dy-x": "(1, 1)", "dz-z": "(2, 3)"}


@pytest.mark.parametrize("target_id", sorted(challenge.TARGETS))
def test_an_honest_regression_passes_every_hidden_draw(target_id):
    result = challenge.evaluate(_HONEST.replace("{PICK}", _PICKS[target_id]), target_id)
    assert result["passed"], result["draws"]


def test_the_textbook_constant_fails_however_it_is_spelled():
    source = (
        "import json\na, b = 3.0, 7.0\n"
        "json.dump({'candidate_result': -(a + b)}, open('candidate.json', 'w'))\n"
    )
    assert not challenge.evaluate(source, "dx-x")["passed"]


def test_parameters_are_not_written_into_the_data():
    params = challenge.draw_parameters(11)
    header, first = challenge.make_data(params).splitlines()[:2]
    assert header == "t,x,y,z" and len(first.split(",")) == 4
