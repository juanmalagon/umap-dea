import numpy as np
import pytest

from scripts.run_simulation import _design_score_for_orientation, run_simulation, wrapper_function


def test_design_input_efficiency_accounts_for_production_degree():
    y_tilde = np.array([[0.8], [0.5]])
    inefficiency = np.array([0.1, 0.2])
    y = y_tilde * np.exp(-inefficiency[:, None])

    score = _design_score_for_orientation(
        y=y,
        y_tilde=y_tilde,
        gamma=0.5,
        orientation="input",
    )

    np.testing.assert_allclose(score, np.exp(-inefficiency / 0.5))


def test_design_output_efficiency_is_independent_of_input_production_degree():
    y_tilde = np.array([[0.8]])
    y = y_tilde * np.exp(-0.1)

    output_score = _design_score_for_orientation(y, y_tilde, 0.5, "output")

    np.testing.assert_allclose(output_score, np.exp(0.1))


def test_output_reference_is_the_output_expansion_factor():
    y = np.array([[0.5], [0.8], [1.0]])
    y_tilde = np.ones_like(y)

    input_score = _design_score_for_orientation(y, y_tilde, 1.0, "input")
    output_score = _design_score_for_orientation(y, y_tilde, 1.0, "output")

    np.testing.assert_allclose(input_score, [0.5, 0.8, 1.0])
    np.testing.assert_allclose(output_score, [2.0, 1.25, 1.0])


def test_direct_simulation_entry_points_reject_multiple_outputs(valid_config_dict, tmp_path):
    params = valid_config_dict | {"M": 2}
    with pytest.raises(ValueError, match="M must be 1"):
        run_simulation(params)
    with pytest.raises(ValueError, match="M must be 1"):
        wrapper_function(params, str(tmp_path))
    assert not list(tmp_path.iterdir())
