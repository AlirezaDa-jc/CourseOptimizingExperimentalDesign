import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp

from resources.ddm import DDMPlayer
from resources.twoafc_tools import candidate_grid

# ==================================================
# 1. Model Definitions
# ==================================================

# 1. Model Definitions

MODELS = [
    "ratio_only",
    "linear_modulation"
]


def predict_probability(
    model,
    ratio,
    scatteredness,
    parameters
):
    r = np.asarray(ratio) - 0.5
    s = np.asarray(scatteredness)

    if model == "ratio_only":
        alpha = parameters[0]

        z = alpha * r

    elif model == "linear_modulation":
        alpha, beta = parameters

        effective_slope = alpha * (1 - beta * s)

        z = effective_slope * r

    else:
        raise ValueError(f"Unknown model: {model}")

    return expit(z)

# ==================================================
# 2. Model and Parameter Priors
# ==================================================
def initialize_priors():
    """
    Initialize model probabilities, parameter grids,
    and parameter prior probabilities.
    """

    # Equal prior probability for each model
    model_priors = {
        model: 1.0 / len(MODELS)
        for model in MODELS
    }

    # Parameter spaces
    alpha = np.linspace(0, 40, 81)
    beta = np.linspace(0, 1, 41)

    # All parameter combinations for linear modulation
    alpha_grid, beta_grid = np.meshgrid(
        alpha, beta, indexing="ij"
    )

    parameter_grids = {
        "ratio_only": alpha.reshape(-1, 1),

        "linear_modulation": np.column_stack([
            alpha_grid.ravel(),
            beta_grid.ravel()
        ])
    }

    # Uniform probability mass within each model
    parameter_priors = {
        model: np.full(
            len(grid),
            1.0 / len(grid)
        )
        for model, grid in parameter_grids.items()
    }

    return model_priors, parameter_grids, parameter_priors

# ==================================================
# 3. Likelihood
# ==================================================

def calculate_log_likelihood(model, data, parameter_grid):
    """
    Calculate the log-likelihood of the observed data
    for every parameter configuration of a given model.

    Returns:
        np.ndarray: One log-likelihood per parameter configuration.
    """
    # Exclude time-outs and missing responses
    data = data[data["choice_blue"].isin([0, 1])]

    # Extract observed experimental designs
    ratio = data["ratio"].to_numpy()[None, :]
    scatteredness = data["scatteredness"].to_numpy()[None, :]

    # Extract actual participant responses
    choices = data["choice_blue"].to_numpy()[None, :]

    # Reshape parameters for broadcasting
    parameters = parameter_grid.T[:, :, None]

    # Calculate predicted probabilities
    probabilities = predict_probability(
        model,
        ratio,
        scatteredness,
        parameters
    )

    # Prevent numerical problems with log(0)
    probabilities = np.clip(
        probabilities, 1e-12, 1 - 1e-12
    )

    # Bernoulli log-likelihood for each observation
    log_likelihoods = (
        choices * np.log(probabilities)
        + (1 - choices) * np.log1p(-probabilities)
    )

    # Sum across all observed trials
    return np.sum(log_likelihoods, axis=1)


# ==================================================
# 4. Bayesian Updating
# ==================================================
def update_posteriors(data):
    """
    Calculate model and parameter posterior probabilities
    using all observed participant data.
    """

    # Initialize original priors
    model_priors, parameter_grids, parameter_priors = (
        initialize_priors()
    )

    parameter_posteriors = {}
    log_model_evidence = {}

    # ----------------------------------------------
    # 1. Parameter updating (Equation 2.3)
    # ----------------------------------------------

    for model in MODELS:

        # Calculate likelihood for every parameter
        log_likelihoods = calculate_log_likelihood(
            model,
            data,
            parameter_grids[model]
        )

        # Convert parameter priors to log-space
        log_prior = np.log(parameter_priors[model])

        # Prior × Likelihood in log-space
        log_weights = log_prior + log_likelihoods

        # Calculate marginal likelihood
        log_evidence = logsumexp(log_weights)

        # Normalize parameter posterior
        parameter_posteriors[model] = np.exp(
            log_weights - log_evidence
        )

        # Store model evidence for model updating
        log_model_evidence[model] = log_evidence

    # ----------------------------------------------
    # 2. Model updating (Equation 2.4)
    # ----------------------------------------------

    log_model_weights = np.array([
        np.log(model_priors[model])
        + log_model_evidence[model]
        for model in MODELS
    ])

    # Normalize across all competing models
    log_normalizer = logsumexp(log_model_weights)

    model_probabilities = np.exp(
        log_model_weights - log_normalizer
    )

    model_posteriors = dict(
        zip(MODELS, model_probabilities)
    )

    return (
        model_posteriors,
        parameter_grids,
        parameter_posteriors
    )


# ==================================================
# 5. Predictive Distributions
# ==================================================


# ==================================================
# 6. Mutual Information
# ==================================================


# ==================================================
# 7. Design Optimization
# ==================================================


# ==================================================
# 8. Adaptive Sampler
# ==================================================


def my_sampler(gp, data, n, rng):
    raise NotImplementedError("ADO sampler is not complete yet.")

# ==================================================
# 9. Testing and Validation
# ==================================================
def test_model_definitions():

    # Ratio-only model must ignore scatteredness.
    p1 = predict_probability(
        "ratio_only", 0.7, 0.0, [24]
    )

    p2 = predict_probability(
        "ratio_only", 0.7, 1.0, [24]
    )

    assert np.isclose(p1, p2)

    # Linear modulation must reduce sensitivity.
    p_low = predict_probability(
        "linear_modulation", 0.7, 0.0, [24, 2/3]
    )

    p_high = predict_probability(
        "linear_modulation", 0.7, 1.0, [24, 2/3]
    )

    assert p_low > p_high > 0.5

    # Balanced ratio must produce 50% probability.
    for s in np.linspace(0, 1, 11):

        p = predict_probability(
            "linear_modulation", 0.5, s, [24, 2/3]
        )

        assert np.isclose(p, 0.5)

    # Beta = 0 must recover the ratio-only model.
    p_ratio = predict_probability(
        "ratio_only", 0.7, 0.8, [24]
    )

    p_linear = predict_probability(
        "linear_modulation", 0.7, 0.8, [24, 0]
    )

    assert np.isclose(p_ratio, p_linear)

    # Swapping colors must reverse the probability.
    p_blue = predict_probability(
        "linear_modulation", 0.7, 0.8, [24, 2/3]
    )

    p_orange = predict_probability(
        "linear_modulation", 0.3, 0.8, [24, 2/3]
    )

    assert np.isclose(p_blue + p_orange, 1.0)

    print(f"Ratio only: {p1:.4f}")
    print(f"Linear, low scatteredness: {p_low:.4f}")
    print(f"Linear, high scatteredness: {p_high:.4f}")

    print("All model definition tests passed.")

def test_priors():

    model_priors, grids, priors = initialize_priors()

    # Check that all dictionaries contain the correct models
    assert set(model_priors) == set(MODELS)
    assert set(grids) == set(MODELS)
    assert set(priors) == set(MODELS)

    # Model probabilities must sum to one
    assert np.isclose(sum(model_priors.values()), 1.0)

    # Check grid dimensions
    assert grids["ratio_only"].shape == (81, 1)
    assert grids["linear_modulation"].shape == (3321, 2)

    # Check parameter ranges
    assert np.all(grids["ratio_only"][:, 0] >= 0)
    assert np.all(grids["ratio_only"][:, 0] <= 40)

    assert np.all(grids["linear_modulation"][:, 0] >= 0)
    assert np.all(grids["linear_modulation"][:, 0] <= 40)

    assert np.all(grids["linear_modulation"][:, 1] >= 0)
    assert np.all(grids["linear_modulation"][:, 1] <= 1)

    for model in MODELS:

        assert np.isclose(model_priors[model], 0.5)
        assert np.isclose(priors[model].sum(), 1.0)
        assert len(grids[model]) == len(priors[model])
        assert np.all(priors[model] >= 0)

        print(
            f"{model}: "
            f"model_prior={model_priors[model]:.4f}, "
            f"grid_shape={grids[model].shape}, "
            f"prior_sum={priors[model].sum():.4f}"
        )

    print("All prior tests passed.")
    
def test_log_likelihood():

    _, grids, _ = initialize_priors()

    # Artificial participant data
    data = pd.DataFrame({
        "ratio": [0.7, 0.2, 0.9],
        "scatteredness": [0.2, 0.6, 0.4],
        "choice_blue": [1, 0, 1]
    })

    for model in MODELS:

        ll = calculate_log_likelihood(
            model,
            data,
            grids[model]
        )

        # Test output dimensions
        assert ll.shape == (len(grids[model]),)

        # Test numerical stability
        assert np.all(np.isfinite(ll))

        # Log-likelihood cannot be positive
        assert np.all(ll <= 0)

        # Find best parameter configuration
        best_index = np.argmax(ll)
        best_parameters = grids[model][best_index]

        print(f"\nModel: {model}")
        print(f"Output shape: {ll.shape}")
        print(f"Best parameters: {best_parameters}")
        print(f"Best log-likelihood: {ll[best_index]:.4f}")

        # Test empty data
        empty_ll = calculate_log_likelihood(
            model,
            data.iloc[:0],
            grids[model]
        )

        assert np.allclose(empty_ll, 0)

    # Test that better predictions have higher likelihood
    ratio_ll = calculate_log_likelihood(
        "ratio_only",
        data,
        np.array([[0], [5], [10]])
    )

    assert ratio_ll[2] > ratio_ll[1] > ratio_ll[0]
    # Test that time-outs and missing responses are ignored
    data_with_timeouts = pd.concat([
        data,
        pd.DataFrame({
            "ratio": [0.5, 0.6],
            "scatteredness": [1.0, 0.8],
            "choice_blue": [-1, np.nan]
        })
    ], ignore_index=True)

    for model in MODELS:

        original_ll = calculate_log_likelihood(
            model,
            data,
            grids[model]
        )

        timeout_ll = calculate_log_likelihood(
            model,
            data_with_timeouts,
            grids[model]
        )

        assert np.allclose(original_ll, timeout_ll)

    print("Time-out handling test passed.")

    print("\nAll likelihood tests passed.")

def test_bayesian_updating():

    # Artificial participant responses
    data = pd.DataFrame({
        "ratio": [0.8, 0.2, 0.9, 0.1] * 5,
        "scatteredness": [0.2, 0.2, 0.8, 0.8] * 5,
        "choice_blue": [1, 0, 1, 0] * 5
    })

    model_posteriors, grids, parameter_posteriors = (
        update_posteriors(data)
    )

    # Test 1: Model probabilities sum to one
    assert np.isclose(
        sum(model_posteriors.values()), 1.0
    )

    for model in MODELS:

        posterior = parameter_posteriors[model]

        # Test 2: Parameter probabilities sum to one
        assert np.isclose(posterior.sum(), 1.0)

        # Test 3: Correct dimensions
        assert posterior.shape == (len(grids[model]),)

        # Test 4: Numerical stability
        assert np.all(np.isfinite(posterior))
        assert np.all(posterior >= 0)

        # Find most probable parameter configuration
        best_index = np.argmax(posterior)
        best_parameters = grids[model][best_index]

        print(f"\nModel: {model}")
        print(
            f"Model posterior: "
            f"{model_posteriors[model]:.4f}"
        )
        print(f"MAP parameters: {best_parameters}")
        print(f"Parameter posterior sum: {posterior.sum():.4f}")

    # Test 5: Ratio should be favored for this dataset
    assert max(
        model_posteriors,
        key=model_posteriors.get
    ) == "ratio_only"

    # Test 6: Empty data must reproduce original priors
    original_models, _, original_parameters = (
        initialize_priors()
    )

    empty_models, _, empty_parameters = (
        update_posteriors(data.iloc[:0])
    )

    for model in MODELS:

        assert np.isclose(
            empty_models[model],
            original_models[model]
        )

        assert np.allclose(
            empty_parameters[model],
            original_parameters[model]
        )

    # Test 7: Repeated calls produce identical results
    repeated_models, _, repeated_parameters = (
        update_posteriors(data)
    )

    for model in MODELS:

        assert np.isclose(
            repeated_models[model],
            model_posteriors[model]
        )

        assert np.allclose(
            repeated_parameters[model],
            parameter_posteriors[model]
        )

    print("\nAll Bayesian updating tests passed.")

def test_model_recovery():

    rng = np.random.default_rng(42)

    n_trials = 2000

    ratio = rng.uniform(0.1, 0.9, n_trials)
    scatteredness = rng.uniform(0, 1, n_trials)

    generating_models = {
        "ratio_only": [24],
        "linear_modulation": [24, 2/3]
    }

    for true_model, true_parameters in generating_models.items():

        # Generate probabilities using the true model
        probabilities = predict_probability(
            true_model,
            ratio,
            scatteredness,
            true_parameters
        )

        # Generate stochastic participant responses
        choices = rng.binomial(1, probabilities)

        data = pd.DataFrame({
            "ratio": ratio,
            "scatteredness": scatteredness,
            "choice_blue": choices
        })

        # Infer which model generated the data
        model_posteriors, _, _ = update_posteriors(data)

        recovered_model = max(
            model_posteriors,
            key=model_posteriors.get
        )

        print(f"\nTrue model: {true_model}")
        print(f"True parameters: {true_parameters}")

        for model, probability in model_posteriors.items():
            print(f"{model}: {probability:.6f}")

        print(f"Recovered model: {recovered_model}")

        assert recovered_model == true_model

    print("\nAll model recovery tests passed.")

def test_ddm_equivalence():

    player = DDMPlayer(
        threshold=0.5,
        slope=24,
        slope_scat=-16
    )

    for r in np.linspace(0.1, 0.9, 21):
        for s in np.linspace(0, 1, 6):

            ours = predict_probability(
                "linear_modulation",
                r,
                s,
                [24, 2/3]
            )

            theirs = player.p_blue(r, s)

            assert np.isclose(ours, theirs)

    print("DDM probability equivalence test passed.")


if __name__ == "__main__":

    test_model_definitions()
    test_priors()
    test_ddm_equivalence()
    test_log_likelihood()
    test_bayesian_updating()
    test_model_recovery()

    print("\nAll tests passed successfully.")
