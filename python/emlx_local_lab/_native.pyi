import numpy as np
from numpy.typing import NDArray

def rotate32(x: NDArray[np.float32], tau: float, omega: float, initial: tuple[float, float]) -> NDArray[np.float32]: ...
def rotate64(x: NDArray[np.float64], tau: float, omega: float, initial: tuple[float, float]) -> NDArray[np.float64]: ...

def backward32(
    states: NDArray[np.float32], grad: NDArray[np.float32], tau: float, omega: float,
    initial: tuple[float, float], terminal: tuple[float, float],
) -> tuple[NDArray[np.float32], NDArray[np.float32], float, float]: ...
def backward64(
    states: NDArray[np.float64], grad: NDArray[np.float64], tau: float, omega: float,
    initial: tuple[float, float], terminal: tuple[float, float],
) -> tuple[NDArray[np.float64], NDArray[np.float64], float, float]: ...
