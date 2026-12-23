# EMLX · integración local 0.1.1.dev6

[Hoja de ruta](../ROADMAP.md)

EMLX es un nombre de trabajo independiente de BMLX, EMLLM y Apple MLX. El propietario eligió eml-recurrence. Desde dev6 usa import eml_recurrence en un entorno nuevo. No se ofrece alias de emlx_local_lab. Código Apache-2.0. Sin publicación. [API por lotes](batch.md).

## Capas y dependencias

- El workspace conserva emlx-core 0.1.0 en crates/emlx-core. Su única dependencia es la biblioteca estándar. Para trabajar sin Python usa cargo test -p emlx-core --locked.
- crates/emlx-python enlaza ese núcleo con PyO3 y rust-numpy. Solo esta capa traduce objetos y excepciones y recorre el vector desde Rust. Cargo.lock fija las dependencias.
- python/eml_recurrence valida el contrato público. Solo requiere NumPy en ejecución. python/tests verifica el wheel instalado y examples contiene el ejemplo mínimo.
- reference y tests contienen el modelo matemático y sus pruebas originales. Sus gradientes pertenecen al experimento Python. Ninguna de estas carpetas se importa en el paquete.
- benchmarks conserva resultados históricos de 0.1.0 y herramientas opcionales. Se separaron las funciones de paridad y muestreo de paired_case para cumplir CCN. No se volvieron a medir tiempos ni se validó PyTorch en este hito.
- openspec/changes/add-cpu-wheel contiene la especificación. [Próximos hitos](../openspec/roadmap.md). Los workflows comprueban referencias y wheel por separado. El artefacto de CI queda en el workflow, sin publicar en registros.

## Instalación y uso

Con CPython 3.12 sobre Linux x86-64 con glibc 2.34 o posterior, desde la carpeta del wheel descargado y en un entorno virtual nuevo:

```sh
python -m pip install ./eml_recurrence-0.1.1.dev6-cp312-cp312-manylinux_2_34_x86_64.whl
```

```python
import numpy as np
from eml_recurrence import rotate

x = np.array([1, 0, 0], dtype=np.float32)
y = rotate(x, tau=4096, omega=0.0005)
next_y = rotate(x, tau=4096, omega=0.0005, initial=y[-1])
```

rotate(x, *, tau, omega, initial=(0., 0.)) devuelve un nuevo ndarray (N, 2) del mismo dtype. Cada fila contiene la parte real e imaginaria después de incorporar x[i]. Para N=0 conserva el estado inicial por separado. Con q=exp(-1/tau), a=q cos(omega), b=q sin(omega), cada paso calcula simultáneamente (a r − b s + x[i], b r + a s). Los coeficientes se calculan en FP64 y se redondean una vez para FP32. El tiempo y la memoria de salida crecen linealmente. El estado de trabajo tiene tamaño constante. El GIL se mantiene durante la llamada.

- TypeError para x con máscaras, listas, enteros, tipos distintos de float32/float64 nativos y parámetros incompatibles.
- ValueError para rango distinto de uno, memoria sin alinear o no contigua en C, estado inicial de longitud distinta de dos, tau no positivo o no finito y omega no finito. tau se expresa en pasos y omega en radianes por paso.
- Se admite lectura sin escritura. No se copia x ni se modifica. Para convertir explícitamente usa np.require(x, dtype=np.float64, requirements=["C", "A"]). NaN e infinitos en las muestras o estado se propagan según la aritmética flotante.

## Contrato de dev2 y migración desde dev1

rotate conserva su firma. Consulta [rotate_backward](backward.md) para calcular gradientes. tau, omega e initial se pasan por nombre. Usa escalares enteros o flotantes Python o NumPy para tau y omega. Se rechazan booleanos, complejos, cadenas, arrays escalares y máscaras con TypeError, incluso donde antes podía ocurrir una conversión implícita. Para un array de dimensión cero que represente un parámetro real, extrae el valor con .item().

initial acepta una tupla o lista de dos escalares reales o un vector NumPy de forma (2,) con dtype entero o flotante sin máscara. Se leen solo esos dos valores y se convierten a la precisión de x. Una forma de array incorrecta produce ValueError. Los tipos de componentes inválidos producen TypeError. El estado predeterminado es (0, 0).

La salida es contigua en C y admite escritura independiente. Para continuar usa initial=y[-1] si hay filas. Si vas a descartar el historial, usa y[-1].copy() para evitar que la vista retenga toda la matriz. Un bloque vacío devuelve (0, 2) y el llamador conserva el estado anterior. [Ejemplo por bloques](../examples/chunks.py).

El paquete incluye py.typed. El tipo estático de retorno conserva float32 o float64. Forma, alineación y dominio numérico se comprueban en ejecución. [Especificación](../openspec/changes/stabilize-numpy-api/specs/numpy-api/spec.md).

## Retomar desde el ZIP

Desde emlx con Rust 1.89, rustfmt, Clippy, Node 24 y un venv de Python 3.12 activo:

```sh
python -m pip install maturin==1.17.0 lizard==1.26.2 mypy==1.18.2 -r reference/requirements.txt
OPENSPEC_TELEMETRY=0 npx --yes @fission-ai/openspec@2.4.2 validate --changes --strict
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo test --workspace --release --locked
python -m unittest discover -s tests -v
python scripts/complexity.py
python -m mypy --strict python/eml_recurrence
maturin build --release --locked -o dist
bash scripts/check-wheel.sh dist/*.whl numpy==2.5.5
bash scripts/check-wheel.sh dist/*.whl numpy==1.26.4
```

El último paso crea otro venv temporal fuera del árbol y usa Python aislado. El script de complejidad cuenta funciones de Rust y Python con Lizard y falla a partir de 10. Consulta las versiones probadas en el [informe de M3](backward.md).
