# EMLX · hoja de ruta

**M11 y M10 validados localmente. M7 en revisión.** Siguiente paso de [preparación de la distribución](docs/release.md). Para decidir qué implementar después, consulta el [orden de dependencias](openspec/roadmap.md). Los identificadores se conservan aunque el orden de trabajo cambie.

## Estado y criterios de cierre

Este registro reúne 12 hitos. Hay cinco completos, dos parciales y cinco pendientes. Cada fila describe qué evidencia permite cerrarla. Un resultado desfavorable también sirve si la comparación es válida y reproducible.

| ID | Hito | Estado | Evidencia o criterio para cerrar |
|---|---|---|---|
| M1 | Núcleo y organización | Completo | [Rust independiente](crates/emlx-core/src/lib.rs), [bindings](crates/emlx-python/src/lib.rs) y [6 períodos de 128 a 32 000 pasos](crates/emlx-core/tests/rotation.rs) en debug y release. |
| M4 | API Python de un canal | Completo | [Contrato](docs/python.md) y [dev2](docs/EMLX-0.1.1.dev2-informe.md). 15 pruebas en cada uno de dos entornos NumPy, continuidad exacta FP32 y FP64, máximo CCN 8 entre 70 funciones. |
| M0 | Reproducción independiente | Parcial | Hay [resultados CPU](docs/experiments.md) y CI multiplataforma. Falta publicar el segundo informe con entorno, errores a 255/256/257 pasos y los dos experimentos. Separar redondeo de coeficientes y estado en las 4 combinaciones FP32/FP64. |
| M3 | Backward Rust | Completo en esta rama | [Evidencia dev3](docs/backward.md). Pasaron los controles G de la [matriz](benchmarks/MATRIX.md), incluidas diferencias centrales y continuidad del gradiente para entrada, estado y parámetros. |
| M7 | Rendimiento y memoria CPU | Parcial | [Campaña C](benchmarks/native/README.md) con 36 casos, memoria y control compilado. Revisar la enmienda de agrupación y la variación de llamadas individuales. Los [controles históricos](benchmarks/README.md) cubren NumPy. |
| M10 | Integración de entrenamiento | Completo en esta rama | [T y extensión por lotes](benchmarks/training/README.md) en tres semillas. |
| M11 | Tensores y canales independientes | Completo en esta rama | [Validación M11](docs/batch.md). Criterios originales — especificar forma, strides, vistas y copias en Rust y Python. Verificar 1, 32 y 128 canales, lotes 1 y 4, ambas precisiones y un rechazo de layout inválido por precisión. Contrastar cada canal con M4 y M3 según G. |
| M5 | Primer backend GPU | Pendiente | Completar D en un dispositivo identificado, con transferencias, memoria y sincronización explícitas. |
| M2 | Expresiones complejas | Pendiente | Fijar dominio y rama del logaritmo. Comparar 100 expresiones válidas con evaluación directa FP64, error absoluto ≤ 1e-10 en un dominio acotado, y 10 casos de frontera con conducta especificada. |
| M6 | Lenguaje | Pendiente | Comparar dos predictores de siguiente token con el mismo corpus autorizado, partición, tokenizador, número de tokens y parámetros a ±1 %. Publicar pérdida de validación, tokens/s y coste en tres semillas. |
| M8 | ABI de C | Pendiente | Versionar tamaños, propiedad y errores. Reproducir en un segundo lenguaje 10 vectores por dtype según G y probar al menos tres errores de argumentos. |
| M9 | Distribución | Pendiente | Comparar 1 y 2 trabajadores a lote global fijo durante 100 actualizaciones. Informar diferencias de pérdida, comunicación por paso, memoria, eficiencia y coste en tres semillas. |

La parte por lotes antes incluida en M1 y M4 pasa a M11. M7 cubre el operador y M10 y M6 añaden las comparaciones de entrenamiento y modelo. Los umbrales pendientes son propuestas para revisión antes de medir.

## Evidencia de partida

En [06c90386](https://github.com/SugarFreeDoNoSo/EMLX/commit/06c903865440d8a3d7349ce0ea22f1cb16427679) pasaron cuatro trabajos. [CPU checks](https://github.com/SugarFreeDoNoSo/EMLX/actions/runs/51158727109) verificó Rust y las referencias en Ubuntu y macOS. [Local CPU wheel](https://github.com/SugarFreeDoNoSo/EMLX/actions/runs/51158726623) verificó empaquetado e instalación en Ubuntu. El [gradiente de referencia](tests/test_scan.py) corresponde al scan de Python. La extensión dev2 solo ofrece forward en CPU.

Para cambiar un estado, enlazar el commit, las instrucciones reproducibles y el informe de errores. Mantener la [matriz](benchmarks/MATRIX.md) como fuente única de los protocolos G, C, T y D.

### Distribución experimental después de M10 y M11

En revisión en esta rama. El [control de artefactos](openspec/changes/gate-tested-artifacts/tasks.md) requiere 20 wheels probados desde el mismo sdist, 40 instalaciones limpias y un manifiesto ligado al SHA. Faltan la evidencia completa del candidato y las autorizaciones separadas de [staging y producción](docs/release.md#custodia). La ampliación de operaciones es independiente.
