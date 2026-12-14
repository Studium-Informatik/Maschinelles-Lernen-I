# 1
```python
def james_stein(X, s):
    """Compute the James-Stein mean estimator for samples X of shape (N, d)
    drawn from N(mu, sigma^2 I_d) with known standard deviation sigma > 0.
    Return a 1D NumPy array of shape (d,)."""
    N, d = X.shape

    mu = X.mean(axis=0)
    mu_norm = mu @ mu

    if mu_norm == 0:
        return mu

    return (1 - (d - 2) * s**2 / (N * mu_norm)) * mu
```

# 2
It trades a small squared bias towards the origin for a larger reduction in variance across the 𝑑 ≥3
coordinates, with the largest gain when ‖𝝁‖
is small relative to the noise √𝑑 𝜎/√𝑁
.

# 3
``` python
def bias_variance_regression(sampler, predictor, X, T, nbsamples=25):
    """Estimate test-averaged (bias^2, variance) of a regression predictor over
    nbsamples draws from sampler.sample().
    Return a tuple of two floats: (bias, variance)."""
    Y = np.zeros((nbsamples, len(T)))

    for m in range(nbsamples):
        X_tr, T_tr = sampler.sample()
        predictor.fit(X_tr, T_tr)
        Y[m] = predictor.predict(X)

    Y_mean = np.mean(Y, axis=0)

    bias = np.mean((Y_mean - T) ** 2)
    variance = np.mean(np.var(Y, axis=0, ddof=0))

    return bias, variance
```

# 4
Small scales yield flexible models with high variance, large scales yield rigid models with high bias, and the test MSE cannot drop below the irreducible noise Var⁡(𝜀)
.

# 5
```python
def bias_variance_classification(sampler, predictor, X, T, nbsamples=25):
    """Estimate test-averaged KL (bias, variance) of a probabilistic classifier
    over nbsamples draws from sampler.sample().
    X has shape (N_test, d), T has shape (N_test, C) with positive probabilities.
    Return a tuple of two floats: (bias, variance)."""
    predictions = []

    for _ in range(nbsamples):
        X_tr, T_tr = sampler.sample()
        predictor.fit(X_tr, T_tr)
        predictions.append(np.array(predictor.predict(X), copy=True))

    predictions = np.asarray(predictions)
    log_predictions = np.log(predictions)

    R = np.exp(np.mean(log_predictions, axis=0))
    R /= np.sum(R, axis=1, keepdims=True)

    log_R = np.log(R)

    log_T = np.zeros_like(T, dtype=float)
    np.log(T, out=log_T, where=(T > 0))

    bias = np.mean(np.sum(T * (log_T - log_R), axis=-1))

    variance = np.mean(
        np.sum(R * (log_R - log_predictions), axis=-1)
    )

    return bias, variance
```

# 6
With 𝑅𝑖 ∝exp⁡(𝔼⁡[log⁡
ˆ
𝑃
𝑖])
, the expectation 𝔼⁢[log⁡𝑅𝑖 −log⁡
ˆ
𝑃
𝑖]
is independent of the class 𝑖
, so the cross-term matches 𝔼⁡[𝐷KL⁡(𝑅‖
ˆ
𝑃
)]
.

# 7
If a spurious artifact (such as a copyright tag on horse images) appears throughout the dataset, it is present in both training and validation folds, so cross-validation still rewards the flawed shortcut even though it fails on real-world data.