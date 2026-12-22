"""Referencia NumPy para validar una implementación GPU de memoria recurrente.

Ejecutar con python emlx_scan.py. Probado con NumPy 2.3.5 en CPU.
No mide rendimiento GPU. Cada columna usa coeficientes fijos en el tiempo.
Se aplica un scan inclusivo por duplicación de distancia entre bloques.
Los pasos dentro de un bloque son secuenciales y los bloques son independientes
hasta combinar sus resúmenes. Se conserva el orden cronológico.

Prueba 1. Compara resultados y gradientes con una referencia secuencial.
Prueba 2. Contrasta dos representaciones de una rotación de período muy largo.
"""
import numpy as np


def serial(x, a, b):
    """q[t] = x[t] + a*q[t-1] + b*q[t-2] con estado inicial nulo."""
    t, channels = x.shape
    q = np.zeros((t + 2, channels), dtype=x.dtype)
    for j in range(t):
        q[j+2] = x[j] + a*q[j+1] + b*q[j]
    return q[2:]


def scan(x, a, b, length=256):
    """Versión por bloques. Admite longitudes que no sean potencias de dos."""
    t, channels = x.shape
    if length < 1 or t == 0:
        raise ValueError("Se requieren tamaños positivos.")
    blocks = (t + length - 1) // length
    padded = np.pad(x, ((0, blocks*length-t), (0, 0)))
    seq = padded.reshape(blocks, length, channels)
    local = np.zeros((blocks, length+2, channels), dtype=x.dtype)
    powers = np.zeros((length+2, channels), dtype=x.dtype)
    powers[1] = 1

    # Respuesta de cada bloque con estado inicial cero. La fila superior de
    # A^j, para A = [[a,b],[1,0]], es [powers[j+1], b*powers[j]].
    for j in range(length):
        local[:, j+2] = seq[:, j] + a*local[:, j+1] + b*local[:, j]
        powers[j+2] = a*powers[j+1] + b*powers[j]

    # Cada resumen representa s_final = A^length * s_inicial + (u,v).
    u, v = local[:, -1].copy(), local[:, -2].copy()
    aa, ab = powers[-1], b*powers[-2]
    ba, bb = powers[-2], b*powers[-3]
    distance = 1
    while distance < blocks:
        left, right = slice(None, -distance), slice(distance, None)
        next_u = u[right] + aa*u[left] + ab*v[left]
        next_v = v[right] + ba*u[left] + bb*v[left]
        u[right], v[right] = next_u, next_v
        distance *= 2
        if distance < blocks:
            aa, ab, ba, bb = (
                aa*aa + ab*ba, ab*(aa+bb), ba*(aa+bb), ba*ab + bb*bb
            )

    # El bloque anterior aporta el estado inicial correcto.
    result = local[:, 2:]
    result[1:] += (u[:-1, None, :]*powers[None, 2:]
                   + v[:-1, None, :]*(b*powers[1:-1])[None, :, :])
    return result.reshape(-1, channels)[:t]


def evaluate(method, inputs, dtype):
    """Calcula y, dL/dx y dL/d(a,b,c,d) para L = suma(y*dy)."""
    x, dy, a, b, c, d = (v.astype(dtype, copy=False) for v in inputs)
    q = method(x, a, b)
    y = q*c
    y[1:] += q[:-1]*d

    # El gradiente de la entrada es la misma recurrencia en orden inverso.
    rhs = dy*c
    rhs[:-1] += d*dy[1:]
    dx = method(rhs[::-1], a, b)[::-1]

    def reduce_time(values):
        return np.sum(values, axis=0, dtype=np.float64)

    params = np.array([
        reduce_time(dx[1:]*q[:-1]), reduce_time(dx[2:]*q[:-2]),
        reduce_time(dy*q), reduce_time(dy[1:]*q[:-1]),
    ])
    return y, dx, params


def make_data(t, channels, seed=2026):
    """La mitad de las parejas tienen raíces reales y la otra mitad conjugadas."""
    if channels % 2:
        raise ValueError("La prueba usa un número par de canales.")
    rng = np.random.default_rng(seed)
    p, q = rng.uniform(.2, .995, (2, channels//2))
    radius = rng.uniform(.85, .998, channels//2)
    w = rng.uniform(.07, 3.08, channels//2)
    a = np.r_[p+q, 2*radius*np.cos(w)]
    b = -np.r_[p*q, radius**2]
    c, d = rng.normal(size=(2, channels))
    x, dy = rng.normal(size=(2, t, channels))
    return x, dy, a, b, c, d


def check_gradients():
    """Comprueba las cinco derivadas mediante una diferencia direccional."""
    data = make_data(777, 8)
    rng = np.random.default_rng(9)
    _, dx, dp = evaluate(scan, data, np.float64)

    def loss(values):
        return np.sum(evaluate(serial, values, np.float64)[0]*values[1])

    for index, grad in zip((0, 2, 3, 4, 5), (dx, *dp)):
        h = 1e-6
        direction = rng.normal(size=grad.shape)
        direction /= np.linalg.norm(direction)
        plus, minus = list(data), list(data)
        plus[index] = data[index] + h*direction
        minus[index] = data[index] - h*direction
        numerical = (loss(plus) - loss(minus))/(2*h)
        np.testing.assert_allclose(numerical, np.sum(grad*direction),
                                   rtol=2e-6, atol=2e-6)


def check_blocks():
    data = make_data(32_000, 128)
    reference = evaluate(serial, data, np.float64)
    print("32.000 pasos, 128 pares, 125 bloques de 256 pasos.")
    print("Error relativo L2 respecto del cálculo secuencial FP64")
    for dtype in (np.float64, np.float32):
        test = evaluate(scan, data, dtype)
        for label, actual, wanted in zip(("salida", "dX", "d(a,b,c,d)"), test, reference):
            err = np.linalg.norm(actual-wanted)/np.linalg.norm(wanted)
            print(f"  {dtype.__name__:8}  {label:12}  {err:.4g}")
            if not err < (1e-10 if dtype == np.float64 else 1e-4):
                raise ArithmeticError("Error superior a la tolerancia de esta prueba.")


def long_period(period):
    """La señal ideal es exp(-t/period)*cos(2*pi*t/period)."""
    rho, omega = np.exp(-1/period), 2*np.pi/period
    real = np.float32(rho*np.cos(omega))
    imag = np.float32(rho*np.sin(omega))
    a, b = np.float32(2*real), np.float32(-rho*rho)
    u, v = np.float32(1), np.float32(0)
    previous, current = np.float32(1), real
    for k in range(period):
        u, v = real*u-imag*v, imag*u+real*v
        if k > 0:
            previous, current = current, a*current+b*previous
    return current, u


if __name__ == "__main__":
    check_gradients()
    check_blocks()
    print("\nSalida al cabo de un período. Objetivo exacto  exp(-1) =", np.exp(-1))
    print("Período     Segundo orden FP32    Rotación FP32")
    for period in (128, 1024, 4096, 8192, 16_000, 32_000):
        ar2, rot = long_period(period)
        print(f"{period:7}     {ar2:18.8f}    {rot:13.8f}")
