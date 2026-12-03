"""Heston pricing and path simulation adapted from the course notebook FinMath Seminar 8 (Bashminova D. A.)."""

import numpy as np

NODE_COUNT = 160
UPPER_LIMIT = 200.0
LEGENDRE_NODES, LEGENDRE_WEIGHTS = np.polynomial.legendre.leggauss(NODE_COUNT)
NODES = 0.5 * UPPER_LIMIT * (LEGENDRE_NODES + 1.0)
WEIGHTS = 0.5 * UPPER_LIMIT * LEGENDRE_WEIGHTS


def characteristic_function(u, S, T, v0, kappa, theta, xi, rho, r):
    b = kappa - rho * xi * 1j * u
    d = np.sqrt(b ** 2 + xi ** 2 * (1j * u + u ** 2))
    g = (b - d) / (b + d)
    decay = np.exp(-d * T)

    C = kappa * theta / xi ** 2 * ((b - d) * T - 2.0 * np.log((1.0 - g * decay) / (1.0 - g)))
    D = (b - d) / xi ** 2 * (1.0 - decay) / (1.0 - g * decay)

    return np.exp(C + D * v0 + 1j * u * (np.log(S) + r * T))


def heston_call(S, K, T, v0, kappa, theta, xi, rho, r=0.0):
    parameters = (S, T, v0, kappa, theta, xi, rho, r)



    f1 = characteristic_function(NODES - 1j, *parameters) / characteristic_function(-1j, *parameters)
    f2 = characteristic_function(NODES, *parameters)

    kernel = WEIGHTS * np.exp(-1j * NODES * np.log(K)) / (1j * NODES)


    P1 = 0.5 + np.sum((kernel * f1).real) / np.pi
    P2 = 0.5 + np.sum((kernel * f2).real) / np.pi

    return float(S * P1 - K * np.exp(-r * T) * P2)


def heston_path(steps, v0, kappa, theta, xi, rho, seed, start_price=100.0, days_per_year=252, substeps=8):
    rng = np.random.default_rng(seed)
    dt = 1.0 / (days_per_year * substeps)


    log_price, variance = np.log(start_price), v0
    prices, variances = [start_price], [v0]

    for _ in range(steps):
        for price_shock, independent_shock in rng.standard_normal((substeps, 2)):
            variance_shock = rho * price_shock + np.sqrt(1.0 - rho ** 2) * independent_shock
            positive_variance = max(variance, 0.0)
            step_volatility = np.sqrt(positive_variance * dt)

            
            log_price += -0.5 * positive_variance * dt + step_volatility * price_shock
            variance += kappa * (theta - positive_variance) * dt + xi * step_volatility * variance_shock

        prices.append(np.exp(log_price))
        variances.append(max(variance, 0.0))

    return np.array(prices), np.array(variances)
