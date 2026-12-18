import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp

from resources.ddm import DDMPlayer
from resources.twoafc_tools import candidate_grid

# ==================================================
# 1. Model Definitions
# ==================================================

# 1. Model Definitions

# Pilot responses reached the old cap of 40. Freeze this shared prior for the repeat.
ALPHA_MAX = 120
ALPHA_STEP = 0.5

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
    alpha = np.arange(0, ALPHA_MAX + ALPHA_STEP, ALPHA_STEP)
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
    ratio = data["ratio"].to_numpy(dtype=float)[None, :]
    scatteredness = data["scatteredness"].to_numpy(dtype=float)[None, :]

    # Extract actual participant responses
    choices = data["choice_blue"].to_numpy(dtype=float)[None, :]

    # Reshape parameters for broadcasting
    parameters = parameter_grid.T[:, :, None]

    # Calculate predicted probabilities
    # Reflect orange choices to avoid subtracting saturated probabilities from 1.
    signed_ratio = np.where(choices == 1, ratio, 1 - ratio)
    log_likelihoods = np.log(predict_probability(
        model, signed_ratio, scatteredness, parameters
    ))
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

def predictive_probabilities(
    model,
    designs,
    parameter_grid,
    parameter_posterior
):
    """
    Calculate the posterior predictive probability of a blue
    response under one model for every candidate design.

    Returns:
        np.ndarray: One probability per design.
    """
    designs = np.asarray(designs, dtype=float)

    # Extract candidate designs
    ratio = designs[:, 0][None, :]
    scatteredness = designs[:, 1][None, :]

    # Reshape parameters for broadcasting
    parameters = parameter_grid.T[:, :, None]

    # Predictions for every parameter configuration and design
    probabilities = predict_probability(
        model,
        ratio,
        scatteredness,
        parameters
    )

    # Average over the parameter posterior
    return parameter_posterior @ probabilities


def all_predictive_probabilities(
    designs,
    parameter_grids,
    parameter_posteriors
):
    """
    Calculate the predictive probabilities of all models.

    Returns:
        np.ndarray: One row per model, one column per design.
    """
    return np.stack([
        predictive_probabilities(
            model,
            designs,
            parameter_grids[model],
            parameter_posteriors[model]
        )
        for model in MODELS
    ])


# ==================================================
# 6. Mutual Information
# ==================================================

def mutual_information(model_posteriors, predictive):
    """
    Calculate the mutual information between the model and
    the outcome for every candidate design (Equation 4.2).

    Returns:
        np.ndarray: One value per design (in nats).
    """
    # Model probabilities as a column
    p_model = np.array([
        model_posteriors[model] for model in MODELS
    ])[:, None]

    # Prevent numerical problems with log(0)
    p_blue = np.clip(predictive, 1e-12, 1 - 1e-12)

    # Outcome probabilities given each model (blue, orange)
    p_y_given_m = np.stack([p_blue, 1 - p_blue])

    # Outcome probabilities averaged over models
    p_y = np.sum(
        p_model[None] * p_y_given_m,
        axis=1,
        keepdims=True
    )

    # (Equation 4.2) : p(m) p(y | m, d) log[p(y | m, d) / p(y | d)]
    terms = (
        p_model[None]
        * p_y_given_m
        * (np.log(p_y_given_m) - np.log(p_y))
    )

    # Sum across outcomes and models
    return np.maximum(terms.sum(axis=(0, 1)), 0.0)


# ==================================================
# 7. Design Optimization
# ==================================================

N_FANTASIES = 64


def design_utilities(
    designs,
    model_posteriors,
    parameter_grids,
    parameter_posteriors
):
    """
    Calculate the mutual information of every candidate design.

    Returns:
        np.ndarray: One utility per design.
    """
    predictive = all_predictive_probabilities(
        designs,
        parameter_grids,
        parameter_posteriors
    )

    return mutual_information(model_posteriors, predictive)


def select_design(
    designs,
    model_posteriors,
    parameter_grids,
    parameter_posteriors,
    rng=None
):
    """
    Select the candidate design with the highest mutual
    information.

    Returns:
        tuple: Index of the chosen design, utilities of all designs.
    """
    utilities = design_utilities(
        designs,
        model_posteriors,
        parameter_grids,
        parameter_posteriors
    )

    # Break ties at random
    best = np.flatnonzero(
        np.isclose(utilities, utilities.max())
    )

    if rng is not None and len(best) > 1:
        index = int(rng.choice(best))
    else:
        index = int(best[0])

    return index, utilities


def _sample_fantasy_weights(
    model_posteriors,
    parameter_grids,
    parameter_posteriors,
    n_fantasies,
    rng
):
    """
    Draw imagined true models and parameters from the posterior.

    Returns:
        tuple: True models, true parameters, starting log weights.
    """
    # Draw a model for every fantasy
    p_model = np.array([model_posteriors[m] for m in MODELS])
    true_models = rng.choice(len(MODELS), size=n_fantasies, p=p_model)

    # Draw its parameters from the parameter posterior
    true_params = []
    for k in true_models:
        model = MODELS[k]
        index = rng.choice(
            len(parameter_grids[model]),
            p=parameter_posteriors[model]
        )
        true_params.append(parameter_grids[model][index])

    # Every fantasy starts from the current posterior
    log_weights = {
        model: np.tile(
            np.log(np.maximum(parameter_posteriors[model], 1e-300))
            + np.log(model_posteriors[model] + 1e-300),
            (n_fantasies, 1)
        )
        for model in MODELS
    }

    return true_models, true_params, log_weights


def _fantasy_posteriors(log_weights):
    """
    Normalize the log weights of every fantasy.

    Returns:
        tuple: Model posteriors, parameter posteriors.
    """
    # Log marginal likelihood of every model and fantasy
    log_evidence = np.stack([
        logsumexp(log_weights[m], axis=1) for m in MODELS
    ])

    # Normalize across models
    log_total = logsumexp(log_evidence, axis=0)
    p_model = np.exp(log_evidence - log_total)

    # Normalize within each model
    p_params = {
        m: np.exp(log_weights[m] - log_evidence[i][:, None])
        for i, m in enumerate(MODELS)
    }

    return p_model, p_params


def select_batch(
    designs,
    model_posteriors,
    parameter_grids,
    parameter_posteriors,
    n,
    rng,
    n_fantasies=N_FANTASIES
):
    """
    Select n designs one at a time. Imagined outcomes at the
    chosen designs update the posterior, so each next design
    adds new information instead of repeating the same question.

    Returns:
        list: Indices of the chosen designs.
    """
    designs = np.asarray(designs, dtype=float)

    # Predictions for every parameter configuration and design
    predictions = {
        m: np.clip(
            predict_probability(
                m,
                designs[:, 0][None, :],
                designs[:, 1][None, :],
                parameter_grids[m].T[:, :, None]
            ),
            1e-12, 1 - 1e-12
        )
        for m in MODELS
    }

    true_models, true_params, log_weights = _sample_fantasy_weights(
        model_posteriors,
        parameter_grids,
        parameter_posteriors,
        n_fantasies,
        rng
    )

    chosen = []

    for _ in range(n):
        p_model, p_params = _fantasy_posteriors(log_weights)

        # Average mutual information across fantasies
        # Evaluate all fantasy histories together for the larger grid.
        forecasts = np.stack([p_params[m] @ predictions[m] for m in MODELS])
        utilities = np.zeros(len(designs))
        for s in range(n_fantasies):
            utilities += mutual_information(
                dict(zip(MODELS, p_model[:, s])), forecasts[:, s]
            )
        utilities /= n_fantasies

        # Choose the best design, ties at random
        best = np.flatnonzero(np.isclose(utilities, utilities.max()))
        j = int(rng.choice(best))
        chosen.append(j)

        # Imagine the outcome at the chosen design and update
        for s in range(n_fantasies):
            truth = MODELS[true_models[s]]
            p_blue = predict_probability(
                truth, designs[j, 0], designs[j, 1], true_params[s]
            )
            y = rng.random() < p_blue
            for m in MODELS:
                p = predictions[m][:, j]
                log_weights[m][s] += np.log(p if y else 1 - p)

    return chosen


# ==================================================
# 8. Adaptive Sampler
# ==================================================


def my_sampler(gp, data, n, rng):
    """
    Propose the next n trials with the highest expected
    information about which model is true. The course GP
    (gp) is not used.

    Returns:
        pd.DataFrame: n trials with the columns ratio and scatteredness.
    """
    # Candidate designs from the course grid
    candidates = candidate_grid()
    designs = candidates[["ratio", "scatteredness"]].to_numpy()

    # Update beliefs with all trials so far
    model_posteriors, parameter_grids, parameter_posteriors = (
        update_posteriors(data)
    )

    # Select a batch of informative designs
    chosen = select_batch(
        designs,
        model_posteriors,
        parameter_grids,
        parameter_posteriors,
        n,
        rng
    )

    return candidates.iloc[chosen].reset_index(drop=True)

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
    assert grids["ratio_only"].shape == (241, 1)
    assert grids["linear_modulation"].shape == (9881, 2)

    # Check parameter ranges
    assert np.all(grids["ratio_only"][:, 0] >= 0)
    assert np.all(grids["ratio_only"][:, 0] <= ALPHA_MAX)

    assert np.all(grids["linear_modulation"][:, 0] >= 0)
    assert np.all(grids["linear_modulation"][:, 0] <= ALPHA_MAX)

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

    rare = pd.DataFrame(dict(ratio=[0.9], scatteredness=[0.0], choice_blue=[0]))
    assert np.isclose(calculate_log_likelihood("ratio_only", rare, np.array([[120]]))[0], -48)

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


def example_designs():
    """Test-only grid of (ratio, scatteredness) designs."""
    ratio, scat = np.meshgrid(
        np.linspace(0.1, 0.9, 17),
        np.linspace(0, 1, 11),
        indexing="ij"
    )
    return np.column_stack([ratio.ravel(), scat.ravel()])


def test_predictive_distributions():

    designs = example_designs()
    model_priors, grids, priors = initialize_priors()

    predictive = all_predictive_probabilities(
        designs, grids, priors
    )

    # One probability per model and design, inside [0, 1]
    assert predictive.shape == (len(MODELS), len(designs))
    assert np.all((predictive >= 0) & (predictive <= 1))

    # Balanced ratio: every model predicts 0.5
    balanced = np.isclose(designs[:, 0], 0.5)
    assert np.allclose(predictive[:, balanced], 0.5)

    # Ratio-only ignores scatteredness
    ratio_row = predictive[MODELS.index("ratio_only")]
    for r in np.unique(designs[:, 0]):
        assert np.allclose(
            ratio_row[designs[:, 0] == r],
            ratio_row[designs[:, 0] == r][0]
        )

    # Point-mass posterior reproduces the single prediction
    point = np.zeros(len(grids["linear_modulation"]))
    idx = np.argmin(
        np.abs(grids["linear_modulation"] - [24, 2/3]).sum(axis=1)
    )
    point[idx] = 1.0
    p = predictive_probabilities(
        "linear_modulation", designs,
        grids["linear_modulation"], point
    )
    direct = predict_probability(
        "linear_modulation", designs[:, 0], designs[:, 1],
        grids["linear_modulation"][idx]
    )
    assert np.allclose(p, direct)

    print("All predictive distribution tests passed.")


def test_mutual_information():

    designs = example_designs()
    model_priors, grids, priors = initialize_priors()

    mi = design_utilities(designs, model_priors, grids, priors)

    # Bounds: 0 <= I(M; Y | d) <= H(M) = log 2
    assert np.all(mi >= 0)
    assert np.all(mi <= np.log(2) + 1e-12)

    # Balanced ratio: both models predict 0.5, no information
    balanced = np.isclose(designs[:, 0], 0.5)
    assert np.allclose(mi[balanced], 0)

    # Without scatteredness the models predict the same: beta
    # only acts through s, and alpha has the same prior in both
    no_scat = np.isclose(designs[:, 1], 0)
    assert np.allclose(mi[no_scat], 0)

    # Certain about the model: nothing left to learn
    certain = {"ratio_only": 1.0, "linear_modulation": 0.0}
    assert np.allclose(
        design_utilities(designs, certain, grids, priors), 0
    )

    # Matches a direct two-outcome calculation for one design
    pred = all_predictive_probabilities(designs, grids, priors)
    j = int(np.argmax(mi))
    pm = np.array([model_priors[m] for m in MODELS])
    direct = 0.0
    for y_prob in (pred[:, j], 1 - pred[:, j]):
        p_y = np.sum(pm * y_prob)
        direct += np.sum(pm * y_prob * np.log(y_prob / p_y))
    assert np.isclose(mi[j], direct)

    best = designs[j]
    print(f"Most informative design under the priors: "
          f"ratio={best[0]:.2f}, scatteredness={best[1]:.2f}, "
          f"MI={mi[j]:.4f} nats")

    # The best design uses high scatteredness, where the models differ
    assert best[1] >= 0.8

    print("All mutual information tests passed.")


def test_adaptive_loop():
    """
    Simulate ADO with select_design and update_posteriors,
    against random designs, for both generating models.
    """
    designs = example_designs()
    n_trials = 60
    n_runs = 10

    generating_models = {
        "ratio_only": [24],
        "linear_modulation": [24, 2/3]
    }

    for true_model, true_parameters in generating_models.items():

        final = {"ado": [], "random": []}

        for run in range(n_runs):
            for method in final:
                rng = np.random.default_rng(1000 + run)
                rows = []

                for _ in range(n_trials):
                    posts, grids, par_posts = update_posteriors(
                        pd.DataFrame(
                            rows,
                            columns=["ratio", "scatteredness",
                                     "choice_blue"]
                        )
                    )

                    if method == "ado":
                        j, _ = select_design(
                            designs, posts, grids, par_posts, rng
                        )
                    else:
                        j = int(rng.integers(len(designs)))

                    r, s = designs[j]
                    p = predict_probability(
                        true_model, r, s, true_parameters
                    )
                    rows.append([r, s, int(rng.random() < p)])

                posts, _, _ = update_posteriors(
                    pd.DataFrame(
                        rows,
                        columns=["ratio", "scatteredness",
                                 "choice_blue"]
                    )
                )
                final[method].append(posts[true_model])

        print(f"\nTrue model: {true_model}, {n_trials} trials, "
              f"{n_runs} runs")
        for method, values in final.items():
            print(f"  {method:>6}: mean p(true model) = "
                  f"{np.mean(values):.3f}")

        assert np.mean(final["ado"]) >= np.mean(final["random"]) - 0.05

    print("\nAdaptive loop test passed.")


if __name__ == "__main__":

    test_model_definitions()
    test_priors()
    test_ddm_equivalence()
    test_log_likelihood()
    test_bayesian_updating()
    test_model_recovery()
    test_predictive_distributions()
    test_mutual_information()
    test_adaptive_loop()

    print("\nAll tests passed successfully.")
