import math
import numpy as np 
def elu(x: list, alpha: float = 1.0) -> list:
    """
    Returns ELU applied elementwise to the input values.
    """
    # Write code here
    xs = np.asarray(x, dtype=float)
    result = []
    for x in xs:
        if x > 0:
            x = x
            result.append(x)
        else: 
            x = alpha *(np.exp(x) - 1)
            result.append(x)
    return result