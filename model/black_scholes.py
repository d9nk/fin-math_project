import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

VOLATILITY_RANGE = (1e-6, 5.0)


def d1_d2(S, K, r, sigma, T):
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2


def check_kind(kind):
    if kind not in ("call", "put"):
        raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


def bs_price(S, K, r, sigma, T, kind="call"):
    check_kind(kind)
    d1, d2 = d1_d2(S, K, r, sigma, T)


    if kind == "call":
        return S * ndtr(d1) - K * np.exp(-r * T) * ndtr(d2)
    

    return K * np.exp(-r * T) * ndtr(-d2) - S * ndtr(-d1)


def bs_delta(S, K, r, sigma, T, kind="call"):
    check_kind(kind)
    d1, _ = d1_d2(S, K, r, sigma, T)


    if kind == "call":
        return ndtr(d1)
    
    return ndtr(d1) - 1.0


def bs_gamma(S, K, r, sigma, T):
    d1, _ = d1_d2(S, K, r, sigma, T)
    density = np.exp(-0.5 * d1 ** 2) / np.sqrt(2 * np.pi)


    return density / (S * sigma * np.sqrt(T))


def implied_vol(price, S, K, r, T, kind="call"):

    low, high = VOLATILITY_RANGE
    lowest = bs_price(S, K, r, low, T, kind)
    highest = bs_price(S, K, r, high, T, kind)

    
    if not lowest < price < highest:
        return np.nan

    return brentq(lambda sigma: bs_price(S, K, r, sigma, T, kind) - price, low, high)
