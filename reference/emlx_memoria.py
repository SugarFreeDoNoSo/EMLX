"""Aprender el decaimiento y la fase de una memoria de dos dimensiones.

Ejecución con Python 3.10 o posterior, NumPy y SciPy instalados
    python emlx_memoria.py

Versiones usadas en la prueba original
    Python 3.12, NumPy 2.3.5, SciPy 1.17.0

Prueba numérica autocontenida. Usa E(x, 1) en la transición y aritmética
convencional en el resto. No importa el motor Rust ni expande un grafo EML.
Se ajusta la respuesta a un impulso. El primer valor tiene índice k = 0.
Los modelos oscilatorio y diagonal usan dos estados. El tercer modelo
aprende una recurrencia real de segundo orden que admite ambos regímenes.
La medición fuera de muestra compara con la señal limpia, sin realimentar
valores observados. Los tres modelos reciben los mismos datos, número
de parámetros, arranques y límite de evaluaciones por arranque.

Para una secuencia de entradas reales, usar prepare_memory una vez y
llamar a memory_step por muestra. check_stream muestra un ejemplo.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import lfilter

N_TRAIN, N_TOTAL = 64, 256
SEEDS, STARTS = 10, 16
NOISE = 0.01
K = np.arange(N_TOTAL)
TRAIN = K[:N_TRAIN]
SMALLEST_RATE, LARGEST_RATE = 1e-5, 12.0
MAX_RADIUS = np.exp(-SMALLEST_RATE)


def eml(x, y):
    """Solo se invoca con y = 1, donde el logaritmo es cero."""
    return np.exp(x) - np.log(y)


def pole(s, omega):
    """s = log(1/tau). La magnitud del polo siempre es menor que 1."""
    rate = eml(s, 1.0)
    return eml(-rate + 1j * omega, 1.0), rate


def oscillating(p, k):
    """Devuelve y_k y sus derivadas respecto de cuatro parámetros reales."""
    s, omega, c, d = p
    lam, rate = pole(s, omega)
    state = lam ** k
    y = c * state.real + d * state.imag
    dy = np.column_stack((
        -rate * k * y,
        k * (d * state.real - c * state.imag),
        state.real, state.imag,
    ))
    return y, dy


def diagonal(p, k):
    """Dos polos reales independientes. Admite también radios con signo."""
    a, b, c, d = p
    u, v = a ** k, b ** k
    prev = np.maximum(k - 1, 0)
    dy = np.column_stack((c * k * a ** prev, d * k * b ** prev, u, v))
    return c * u + d * v, dy


def coefficients(u, v):
    """Para |r|, |b| < 1, las raíces de z² - r(1-b)z - b están en el disco unidad."""
    e = eml(2 * np.array([u, v]), 1.0)
    r, b = (e - 1.0) / (e + 1.0)  # tanh de u y de v
    return r * (1 - b), b, r


def prepare_memory(p):
    """Calcula los coeficientes una vez por actualización de los pesos.

    p tiene forma (4,) para un canal o (4, canales) para varios en paralelo.
    y0 e y1 codifican los dos primeros valores de la respuesta al impulso.
    """
    u, v, y0, y1 = p
    a, b, _ = coefficients(u, v)
    return a, b, y0, y1 - a * y0


def memory_step(x, state, weights):
    """Actualiza dos registros reales por canal y devuelve salida y nuevo estado."""
    a, b, c, d = weights
    last, older = state
    current = x + a * last + b * older
    return c * current + d * last, (current, last)


def adaptive(p, k):
    """y[n] = a*y[n-1] + b*y[n-2], con y[0] e y[1] aprendidos.

    k es el prefijo consecutivo 0, ..., N-1. Las derivadas satisfacen la
    misma recurrencia con distintos impulsos y términos de entrada.
    """
    u, v, y0, y1 = p
    a, b, r = coefficients(u, v)
    den = [1.0, -a, -b]
    inputs = np.zeros(len(k))
    inputs[:2] = y0, y1 - a * y0
    y = lfilter([1.0], den, inputs)
    sources = np.zeros((4, len(k)))
    sources[0, 2:] = y[1:-1]
    sources[1, 2:] = y[:-2]
    sources[2, :2] = 1.0, -a
    sources[3, 1] = 1.0
    da, db, dy0, dy1 = lfilter([1.0], den, sources, axis=1)
    jac = np.column_stack(((1-r*r)*(1-b)*da, (1-b*b)*(db-r*da), dy0, dy1))
    return y, jac


def simulate_real(p):
    """Ejecuta la memoria oscilatoria con dos registros reales acoplados."""
    s, omega, c, d = p
    radius = np.exp(-np.exp(s))
    a, b = radius * np.cos(omega), radius * np.sin(omega)
    x, y = 1.0, 0.0
    result = []
    for _ in K:
        result.append(c * x + d * y)
        x, y = a * x - b * y, b * x + a * y
    return np.array(result)


def initial_points(model):
    """16 arranques deterministas por modelo. No se consulta la señal de prueba."""
    if model is oscillating:
        for j in range(STARTS):
            yield -np.log(N_TRAIN), np.pi * (j + 0.5) / STARTS
    elif model is diagonal:
        rng = np.random.default_rng(401)
        for j in range(STARTS):
            tau = np.exp(rng.uniform(np.log(0.5), np.log(4 * N_TRAIN), 2))
            signs = [(1, 1), (1, -1), (-1, -1), (-1, 1)][j % 4]
            yield np.exp(-1.0 / tau) * signs
    else:
        # Ocho pares de raíces reales y ocho pares conjugados, sin usar
        # los períodos ni las constantes de tiempo de los objetivos.
        for j, (p, q) in enumerate(initial_points(diagonal)):
            if j < STARTS // 2:
                a, b = p + q, -p * q
            else:
                radius = np.exp(-1.0 / N_TRAIN)
                phase = np.pi * (j - STARTS // 2 + 0.5) / (STARTS // 2)
                a, b = 2 * radius * np.cos(phase), -(radius ** 2)
            yield np.arctanh(a / (1 - b)), np.arctanh(b)


def fit(model, observations):
    """Mínimos cuadrados con jacobiano analítico y selección por error de ajuste."""
    if model is oscillating:
        low = [np.log(SMALLEST_RATE), 0, -np.inf, -np.inf]
        high = [np.log(LARGEST_RATE), np.pi, np.inf, np.inf]
    elif model is diagonal:
        high = np.array([MAX_RADIUS, MAX_RADIUS, np.inf, np.inf])
        low = -high
    else:
        high = np.array([9., 9., np.inf, np.inf])
        low = -high
    best = None
    for first, second in initial_points(model):
        basis = model([first, second, 0, 0], TRAIN)[1][:, 2:]
        weights = np.linalg.lstsq(basis, observations, rcond=None)[0]
        trial = least_squares(
            lambda p: model(p, TRAIN)[0] - observations,
            [first, second, *weights],
            jac=lambda p: model(p, TRAIN)[1],
            bounds=(low, high), max_nfev=250, x_scale='jac',
        )
        if trial.success and (best is None or trial.cost < best.cost):
            best = trial
    if best is None:
        raise RuntimeError("Ningún ajuste convergió.")
    return best.x


def check_gradients():
    """Contrasta cada derivada con diferencias centrales."""
    for model, point in [(oscillating, [-4, 0.2, 0.8, 0.3]),
                         (diagonal, [-0.7, 0.95, 0.3, 0.9]),
                         (adaptive, [1.6, -2.3, 1.0, 0.9]),
                         (adaptive, [2.6, -0.7, 0.4, 0.3])]:
        p = np.array(point, dtype=float)
        jac = model(p, TRAIN)[1]
        for j, h in enumerate(np.eye(4) * 1e-6):
            diff = (model(p + h, TRAIN)[0] - model(p - h, TRAIN)[0]) / 2e-6
            np.testing.assert_allclose(diff, jac[:, j], atol=1e-7, rtol=1e-6)


def check_stream():
    """Compara dos canales en paralelo con la convolución causal de referencia."""
    p = np.array([[1.6, -2.3, 1.0, 0.9], [2.6, -0.7, 0.4, 0.3]]).T
    weights = prepare_memory(p)
    inputs = np.random.default_rng(12).normal(size=(N_TOTAL, 2))
    outputs = np.empty_like(inputs)
    state = np.zeros(2), np.zeros(2)
    for t, x in enumerate(inputs):
        outputs[t], state = memory_step(x, state, weights)
    for channel in range(2):
        response = adaptive(p[:, channel], K)[0]
        reference = np.convolve(inputs[:, channel], response)[:N_TOTAL]
        np.testing.assert_allclose(outputs[:, channel], reference, atol=1e-10, rtol=1e-10)


def run():
    check_gradients()
    check_stream()
    signals = {
        "Oscilación amortiguada": np.exp(-K / 128) * np.cos(2 * np.pi * K / 16),
        "Dos decaimientos": 0.55 * np.exp(-K / 5) + 0.45 * np.exp(-K / 100),
    }
    print(f"Ajuste 0–{N_TRAIN - 1} con ruido gaussiano de desviación {NOISE}.")
    print(f"Prueba {N_TRAIN}–{N_TOTAL - 1} sin ruido. {SEEDS} semillas, "
          f"{STARTS} inicios por modelo. Cuatro parámetros por modelo.")
    discrepancy = 0.0
    for name, target in signals.items():
        errors, estimates, discriminants = [], [], []
        for seed in range(SEEDS):
            noise = np.random.default_rng(seed).normal(0, NOISE, N_TRAIN)
            observations = target[:N_TRAIN] + noise
            params = fit(oscillating, observations)
            pred = oscillating(params, K)[0]
            equivalent = simulate_real(params)
            discrepancy = max(discrepancy, np.max(abs(pred - equivalent)))
            np.testing.assert_allclose(pred, equivalent, atol=1e-10, rtol=1e-10)
            real_pred = diagonal(fit(diagonal, observations), K)[0]
            flexible = fit(adaptive, observations)
            a, b, _ = coefficients(*flexible[:2])
            discriminants.append(a*a + 4*b)
            poles = np.roots([1, -a, -b])
            if np.max(np.abs(poles)) >= 1:
                raise ArithmeticError("Se obtuvo una transición inestable.")
            adapt_pred = adaptive(flexible, K)[0]
            outputs = np.stack((real_pred, pred, adapt_pred))
            residuals = outputs[:, N_TRAIN:] - target[N_TRAIN:]
            errors.append(np.sqrt(np.mean(residuals ** 2, axis=1)))
            if name == "Oscilación amortiguada":
                estimates.append([np.exp(-params[0]), 2 * np.pi / params[1]])
        print("\n" + name)
        for label, scores in zip(("Diagonal real", "Rotación amortiguada", "Segundo orden"),
                                 np.array(errors).T):
            print(f"  {label:25} RMSE mediana {np.median(scores):.7f}"
                  f"   mín {min(scores):.7f}   máx {max(scores):.7f}")
        count = sum(delta < 0 for delta in discriminants)
        print(f"  Segundo orden con raíces complejas  {count}/{SEEDS} ajustes")
        if estimates:
            tau, period = np.median(estimates, axis=0)
            print(f"  Medianas de tau y período en pasos  {tau:.4f} y {period:.4f}")
    print(f"\nMáxima diferencia frente a la rotación real 2×2  {discrepancy:.3g}")


if __name__ == "__main__":
    run()
