# Orden de trabajo en OpenSpec

El [registro de hitos](../ROADMAP.md) define estado y aceptación. Esta página determina qué debe estar listo antes de abrir cada cambio. Los códigos de protocolo se definen en la [matriz](../benchmarks/MATRIX.md).

| Trabajo | Requiere | Motivo |
|---|---|---|
| M1 | Núcleo | [Integración CPU](changes/add-cpu-wheel/tasks.md). |
| M4 | M1 | [Contrato NumPy](changes/stabilize-numpy-api/tasks.md). |
| M0 | M1 y M4 | Reproducir en paralelo y documentar las diferencias entre sistemas. |
| M3 | M4 | [Contrato y pruebas del gradiente](changes/add-rotate-backward/tasks.md) según G. |
| M7 | M3 | Revisar [mediciones de C](../benchmarks/native/README.md) y [enmienda](changes/measure-cpu-rotation/design.md). |
| M10 | M3, M11 y evidencia numérica de M7 | [SGD y paridad de T](changes/add-cpu-sgd/tasks.md). |
| M11 | M3 | [Lotes y canales](changes/add-batched-rotation/tasks.md) con paridad escalar. |
| M5 | M10 y M11 | Comparar D con el control CPU por canales y con el paso de entrenamiento. |
| M2 | M1 | Línea matemática independiente del camino crítico. |
| M6 | M10 y M11 | Fijar el presupuesto del modelo antes de elegir dispositivo. |
| M8 | M11 | Congelar el contrato tensorial antes de exponerlo por C. |
| M9 | M5 y M6 | Medir escalado a partir de una referencia de un trabajador. |

En cada cambio futuro, definir propuesta, diseño, especificación, tareas y criterios antes de implementar. El [cambio de organización](changes/organize-research-roadmap/tasks.md) cierra solo documentación. Validar desde la raíz con `openspec validate --changes --strict`. Conservar los errores y casos omitidos junto a los resultados.

La [primera distribución](../ROADMAP.md#distribución-experimental) depende de M4, M3, M11 y M10. Conservar las salvedades de M7 sin atribuir ventajas generales. Ver [identidad y empaquetado](changes/name-eml-recurrence/tasks.md), [protocolos](../benchmarks/MATRIX.md) y [condiciones de salida](../docs/release.md).

[Superficie de Python P1–P6](../ROADMAP.md#superficie-pública-de-python) · [Inventario y criterios](changes/map-public-python-apis/specs/api-catalog/spec.md). Esta línea no bloquea la distribución experimental.
