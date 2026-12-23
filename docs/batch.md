# M11 · Lotes y canales en CPU

[Hoja de ruta](../ROADMAP.md)

El submódulo batch de 0.1.1.dev4 añade dos funciones independientes de la [API escalar](python.md). Cada par de índices de lote y canal recorre su propia secuencia. Un único τ positivo finito y un único ω finito en radianes por paso se comparten en toda la llamada. [Ejemplo ejecutable](../examples/batch.py).

```python
import numpy as np
from eml_recurrence import batch

x = np.ones((4, 32, 257), dtype=np.float32)
h = batch.rotate(x, tau=6, omega=0.2)
v = batch.rotate_backward(h, np.ones_like(h), tau=6, omega=0.2)
assert h.shape == (4, 32, 257, 2)
assert v.dx.shape == x.shape
assert v.dinitial.shape == (4, 32, 2)
```

| Argumento o salida | Forma | Significado |
|---|---|---|
| x | B,C,N | Lotes, canales, pasos |
| initial, terminal | B,C,2 | Estado previo y cotangente posterior, ceros por defecto |
| states, grad | B,C,N,2 | Traza posterior a cada paso y derivadas locales |
| dx, dinitial | B,C,N y B,C,2 | Gradientes por secuencia |
| dtau, domega | escalares | Sumas FP64 por lote y luego canal, sin promediar |

B y C positivos, N puede ser cero. Los arrays de una llamada comparten dtype nativo float32 o float64, alineación natural y orden C. Se admiten vistas contiguas de solo lectura. El binding toma prestados los datos y devuelve buffers independientes y escribibles. TypeError indica máscara, tipo o dtype incompatible. ValueError indica forma, layout o parámetros fuera de dominio. No hay difusión automática. Un corte temporal de varias secuencias suele requerir una copia explícita con np.ascontiguousarray.

Para continuar, usar np.ascontiguousarray(h[:, :, -1, :]) como initial del siguiente bloque no vacío. Guardar el estado inicial de cada bloque. En orden inverso, pasar dinitial del bloque siguiente como terminal, añadir la pérdida local una vez y sumar dtau y domega. Un bloque vacío conserva el estado previo y devuelve dx vacío, terminal como dinitial y derivadas escalares cero. El usuario conserva la correspondencia entre traza, parámetros y estado. No hay autograd automático.

## Validación local

[Pruebas públicas](../python/tests/test_batch.py) para 1 y 4 lotes × 1, 32 y 128 canales × dos precisiones con 257 pasos. Igualdad exacta con M4 y M3 por secuencia y suma de parámetros en el mismo orden. Corte tras 256, bloque vacío, cotangente no nula, errores de layout y diferencias centrales FP64 para ambos parámetros. Ejecutar desde la raíz con Rust 1.89, Python 3.12 en un entorno virtual, Maturin 1.17.0, Lizard 1.26.2 y mypy 1.18.2.

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo test --workspace --locked --release
python scripts/complexity.py
python -m mypy --strict python/eml_recurrence
openspec validate --changes --strict
export SOURCE_DATE_EPOCH=1798040704
maturin build --release --locked -o dist
maturin sdist -o dist
bash scripts/check-wheel.sh dist/*.whl numpy==1.26.4
bash scripts/check-wheel.sh dist/*.whl numpy==2.3.5
```

El benchmark M7 conserva su versión dev3 para reproducir los datos originales. Usar su commit y entorno separados.

### Evidencia de esta rama

Linux x86_64, CPython 3.12, Rust 1.89.0, Maturin 1.17.0. Pasaron siete pruebas Rust en cada perfil, Clippy, rustfmt, mypy estricto y 27 pruebas por instalación limpia con NumPy 1.26.4 y 2.3.5. Una tercera instalación desde un wheel reconstruido a partir del sdist pasó las mismas 27 con NumPy 2.3.5. Complejidad máxima 9. Twine aprobó ambos formatos con validación estricta.

Dos builds locales consecutivos con la misma ruta y época generaron los mismos SHA256.

| Artefacto | SHA256 |
|---|---|
| wheel CPython 3.12 manylinux_2_34 x86_64 | 6cd67f06529a5b43c15e9df281c828b54da8c5aa9b0f177ed8dfacf7e3c19306 |
| sdist | 101139d3b36e037d4f11475af107d8443a9408097bdaa2631e6b269130c30c01 |

El [control de dos builds limpios](../scripts/rebuild-sdist.sh) también pasó con `bash scripts/rebuild-sdist.sh dist/*.tar.gz` en la misma ruta temporal. Al cambiar de ruta entre checkout y sdist, cambian la extensión nativa, las referencias absolutas del inventario CycloneDX y RECORD. No hay garantía de igualdad entre rutas o máquinas. Antes de publicar, normalizar el entorno de build, revisar el inventario y verificar de nuevo la matriz de [distribución](release.md).
