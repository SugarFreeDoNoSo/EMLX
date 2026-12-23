# M10 · SGD de una rotación compartida

[Ejemplo](../../examples/sgd.py) · [API](../../python/emlx_local_lab/training.py) · [Datos](results/) · [Resumen](summary.csv)

Se ejecutaron 24 trayectorias de 100 actualizaciones por motor. En las tres semillas de cada combinación de tamaño y precisión bajó la pérdida de validación. Mediana por precisión de 0.65022 a 0.08783. El ángulo final mediano fue 0.19991 y τ llegó a 4.09826 frente a 6 en el generador. El ajuste sigue incompleto. La prueba mide integración con señales sintéticas en CPU, sin evidencia sobre lenguaje, GPU o entrenamiento general.

| Precisión | Casos | Máxima diferencia absoluta T | Máximo absoluto inicial frente a autograd FP64 |
|---|---:|---:|---:|
| FP64 | 12 | 3.56e-15 o menor | 1.25e-14 o menor |
| FP32 | 12 | 1.78e-15 o menor | 9.04e-7 o menor |

En T ambos motores redondean por igual en FP32 y acumulan en FP64. La última columna compara con una referencia de mayor precisión. Antes de cada trayectoria se comprobó G por grupo para H, dx, dh0, dτ y dω. Cada paso se comprobó con los límites de [T](../MATRIX.md) incluida la pérdida sobre datos independientes.

## Uso

training.sgd_step(x, target, tau=4., omega=.43, lr=.01) devuelve loss, dtau, domega y los nuevos tau y omega. Los tres primeros corresponden al estado previo. training.loss evalúa sin actualizar. X tiene forma (B,C,N) y target (B,C,N,2) con el [contrato de M11](../../docs/batch.md), N positivo, estado inicial cero. La pérdida suma ambos componentes al cuadrado y divide por 2BCN. El wheel usa los dos kernels Rust de M11 y NumPy para residuos y pérdida. El control usa PyTorch CPU, VJP manual y torch.optim.SGD sin momentum. Autograd solo participa en la comprobación inicial.

## Reproducción desde la raíz

Los datos originales pertenecen a [dev5](https://github.com/SugarFreeDoNoSo/EMLX/commit/fe52ae43a4eb7ab35ecd76dc063f8d705db344d1). El código actual repite T con eml_recurrence de dev6.

```bash
python -m venv .venv
source .venv/bin/activate
pip install maturin==1.17.0 numpy==2.3.5
maturin build --locked --release -o dist
pip install dist/*.whl
pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
bash benchmarks/training/run.sh fresh
cd benchmarks/training
python report.py
```

El informe lee results, conservado sin cambios. Para analizar fresh usar una copia de la carpeta con fresh como results. Linux AMD EPYC 9V74, CPython 3.12.16, Rust 1.89.0, un hilo por backend, tres procesos concurrentes. Wheel dev5 SHA256 602f1cea503455b6264d2bdbe9676397cb159ab06018c058bd317236d46ad5d9. PCG64 reiniciado por caso, normales de ajuste y luego validación, semillas 2026–2028. SHA256 de X, objetivo, X de validación y objetivo de validación en orden C. Objetivos iguales en ambos motores. Parámetros iniciales (4,.43), objetivo (6,.2), tasa .01.

Los JSONL guardan por checkpoint filas de wheel y torch con τ, ω, pérdida, dτ, dω y validación. En 100 se evalúa también la propuesta siguiente sin aplicarla. max_abs registra máximos de pérdida, dτ, dω, τ nuevo, ω nuevo y validación. G contiene máximo absoluto y L2 relativo. ns contiene lado inicial (0 wheel, 1 torch), tiempo wheel y tiempo torch. Diagnóstico de un paso desde parámetros fijos con datos preparados, sin validación, 10 calentamientos y 30 pares balanceados. p95 individual por rango 29. Sin agrupación ni control del ruido entre procesos. No usar como comparación de velocidad ni como cierre de M7.
