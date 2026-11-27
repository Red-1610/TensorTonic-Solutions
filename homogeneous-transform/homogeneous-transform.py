import numpy as np

def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    """
    Returns transformed points with shape (3,) or (N, 3).
    """
    # Write code here
    T = np.asarray(T, dtype=float)
    pts = np.asarray(points, dtype=float)
    is_single = (pts.ndim == 1)
    if is_single:
        pts = pts[np.newaxis, :]
    ones = np.ones((pts.shape[0],1),dtype=float)
    pts_h = np.hstack([pts,ones])
    transformed_h = pts_h @ T.T
    result = transformed_h[:, :3]

    return result[0] if is_single else result
    pass