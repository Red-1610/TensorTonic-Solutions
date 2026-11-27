import numpy as np
import math

def angle_between_3d(v: list, w: list) -> float:
    """
    Returns the angle as a float.
    """
    # Write code here
    absolute = np.linalg.norm(v) * np.linalg.norm(w)
    dot_prod = np.dot(w,v)
    cos_theta = np.clip(dot_prod/absolute,-1.0,1.0)
    return np.arccos(cos_theta)
    pass