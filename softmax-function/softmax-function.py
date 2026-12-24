import numpy as np

def softmax(x: list) -> np.ndarray:
    
    """
    Returns stable softmax probabilities as a NumPy array matching the shape of x.
    """
    # Write code here
    arr = np.asarray(x,dtype = np.float64)
    shifted = arr - np.max(arr,axis=-1,keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x/np.sum(exp_x,axis=-1,keepdims=True)
    pass