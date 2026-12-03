import numpy as np
from scipy.optimize import brentq

SEARCH_STEP = 0.002
SEARCH_LIMIT = 0.5


def clear_log_price(log_price, net_order, hedge_demand, depth, search_step=SEARCH_STEP, search_limit=SEARCH_LIMIT):
    def excess(new_log_price):
        return net_order + hedge_demand(np.exp(new_log_price)) - depth * (new_log_price - log_price)

    direction = np.sign(excess(log_price))


    if direction == 0:
        return log_price

    near = log_price


    for step in range(1, round(search_limit / search_step) + 1):
        far = log_price + direction * step * search_step

        
        if np.sign(excess(far)) != direction:
            return brentq(excess, near, far)
        near = far

    raise RuntimeError(f"no clearing price within {search_limit} of log price {log_price}")
