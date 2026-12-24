# EMLX · hoja de ruta

Este archivo es la fuente única del estado técnico y de publicación. Describe la rama que contiene la revisión, no una versión ya integrada. Al verificar la pila, [main](https://github.com/SugarFreeDoNoSo/EMLX/tree/06c903865440d8a3d7349ce0ea22f1cb16427679) seguía en dev2. Ver [dependencias](openspec/roadmap.md), [protocolos](benchmarks/MATRIX.md) y [condiciones de publicación](docs/release.md).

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
| M9 | Cómputo distribuido | Pendiente | Comparar 1 y 2 trabajadores a lote global fijo durante 100 actualizaciones. Informar diferencias de pérdida, comunicación por paso, memoria, eficiencia y coste en tres semillas. |

La parte por lotes antes incluida en M1 y M4 pasa a M11. M7 cubre el operador y M10 y M6 añaden las comparaciones de entrenamiento y modelo. Los umbrales pendientes son propuestas para revisión antes de medir.

## Evidencia de partida

En [06c90386](https://github.com/SugarFreeDoNoSo/EMLX/commit/06c903865440d8a3d7349ce0ea22f1cb16427679) pasaron cuatro trabajos. [CPU checks](https://github.com/SugarFreeDoNoSo/EMLX/actions/runs/51158727109) verificó Rust y las referencias en Ubuntu y macOS. [Local CPU wheel](https://github.com/SugarFreeDoNoSo/EMLX/actions/runs/51158726623) verificó empaquetado e instalación en Ubuntu. El [gradiente de referencia](tests/test_scan.py) corresponde al scan de Python. La extensión dev2 solo ofrece forward en CPU.

Para cambiar un estado, enlazar el commit, las instrucciones reproducibles y el informe de errores. Mantener la [matriz](benchmarks/MATRIX.md) como fuente única de los protocolos G, C, T y D.

## Distribución experimental

El objetivo es instalar la API de CPU y reproducir M10. GPU, lenguaje y cómputo distribuido continúan como líneas independientes. Las [instrucciones de salida](docs/release.md) detallan cómo verificar cada condición.

| Área | Evidencia y acción pendiente |
|---|---|
| Identidad | EMLX sigue siendo el repositorio. El propietario eligió eml-recurrence e import eml_recurrence. El [candidato dev6](https://github.com/SugarFreeDoNoSo/EMLX/commit/3af5505715fc2ef2d7cb025b952a0179364d11fe) se probó localmente. El nombre no está reservado. |
| Entrenamiento | [M10](benchmarks/training/README.md) verificó 24 trayectorias sintéticas en CPU y se repitió tras el cambio de nombre. Conservar controles G y T en el SHA candidato. |
| Reproducibilidad | Repetición binaria local con ruta fija. Pendiente entre entornos y rutas, con inspección de inventario y hashes. M0 y M7 mantienen sus salvedades. |
| Paquetes | Cinco wheels Linux manylinux_2_34 y sdist probados localmente. Verificar los [20 destinos y 40 instalaciones](openspec/changes/add-cpu-sgd/matrix.json), incluidos manylinux_2_28, macOS y Windows. |
| CI | Revisar [matriz nativa](https://github.com/SugarFreeDoNoSo/EMLX/actions/runs/51381893126) y controles de cada revisión. Bloquear si hay fallos, cancelaciones o falta evidencia. |
| TestPyPI y PyPI | Sin publicación. Confirmar versión, cuentas del propietario, 2FA y Trusted Publishing con entornos protegidos distintos. Verificar staging antes de pedir aprobación independiente de producción. |
| Documentación | Revisar [entrada en inglés](README.md), [español](README.es.md), [descripción del paquete](PACKAGE.md), ejemplos y notas de cambios antes de subir. |
| Seguridad | Aplicar [reporte privado](SECURITY.md), auditar dependencias, datos sensibles, procedencia y permisos mínimos. No guardar credenciales. |
| Comunidad | [Contribución](CONTRIBUTING.md), [conducta](CODE_OF_CONDUCT.md) y [gobernanza](GOVERNANCE.md). El mantenedor coordina revisiones y versiones. Verificar [Apache-2.0](LICENSE) y avisos aplicables en ambos formatos. |
| Patrocinio personal | [GitHub Sponsors](SUPPORT.md) inactivo. Solo el propietario completa el alta y verifica su página pública antes de habilitar un enlace. Independiente de la distribución. |

## Superficie pública de Python

Esta línea de investigación amplía el plan de los doce hitos. No condiciona la primera distribución experimental. [Catálogo y alcance](docs/api/README.md) · [Métricas por biblioteca y categoría](docs/api/metrics.csv) · [Generador](scripts/api_catalog/build.py) · [OpenSpec](openspec/changes/map-public-python-apis/specs/api-catalog/spec.md).

Las 10 117 familias documentadas y las 6 606 adicionales detectadas por introspección forman una lista de trabajo, sin compromiso de compatibilidad total. Las fases P1–P6 son prioridades de diseño, independientes del estado de M0–M11. Cada fase requiere propuesta propia, revisión de licencias, contratos por nombre y pruebas antes de cambiar el catálogo. Implementar sobre el núcleo independiente y mantener los adaptadores de terceros claramente identificados.

<a id="p1"></a>

### P1 · Tensores y arrays

En revisión en esta rama, [suma en CPU](docs/add.md) con [OpenSpec](openspec/changes/add-p1-sum/tasks.md). Tres correspondencias parciales con una operación funcional. Quedan pendientes las variantes y la paridad completa.

Partir de M4 y M11. Introducir almacenamiento, vistas y propiedad de memoria, tipos, promoción, strides, indexación, difusión, ejes y reducción. Después cubrir máscaras, generadores y semántica de mutación. Empezar por array, tensor, reshape, add y sum con casos de longitud cero, NaN, no contiguos y parámetros out. Comparar por separado NumPy y PyTorch donde difieran. Exigir resultados, tipo, forma, errores y aliasing reproducibles.

<a id="p2"></a>

### P2 · Álgebra y transformadas

Tras P1, comenzar con dot, matmul, solve, QR y SVD. Añadir matrices dispersas, FFT, polinomios y funciones especiales de NumPy y PyTorch. Relacionar el soporte complejo con M2. Validar residuos, mal condicionamiento, ramas, normalización y precisión por dtype. Registrar dependencia de BLAS, LAPACK y otros motores, incluidas licencias y límites de hilos.

<a id="p3"></a>

### P3 · Autograd y optimización

Usar P1 y las operaciones diferenciables de P2. Generalizar M3 y M10 hacia grafos, VJP, JVP, acumulación y ciclos de vida del gradiente. Priorizar backward, grad, módulos lineales, pérdidas y SGD con grupos, estado y momentum antes de Adam y familias de redes. Exigir diferencias finitas, referencias independientes y trayectorias según G y T, incluidos cortes de grafo y casos no diferenciables. Una actualización especializada solo acredita afinidad parcial.

<a id="p4"></a>

### P4 · SciPy y estadística

Sobre P1–P3, abordar primero scipy.special, linalg, sparse, stats y distribuciones. Seguir con optimize, integrate, differentiate, interpolate, señal, FFT, spatial, cluster, ndimage, constantes, ODR, datasets e I/O científico. Incluir también estadística NumPy y distribuciones PyTorch. Exigir dominios, colas, convergencia, estados de salida, errores, formatos y fixtures con procedencia. Delimitar qué contratos dependen de solvers, compiladores o datos externos.

<a id="p5"></a>

### P5 · Intercambio y herramientas

Tras los contratos básicos, abordar carga y guardado, serialización, datos, cadenas, utilidades, testing, tipado e interfaces de extensiones. Revisar con M8 los límites binarios. Validar lectura y escritura cruzadas, errores y datos no confiables. Para herramientas históricas o específicas de otro proyecto, documentar si procede un adaptador, una implementación o una exclusión razonada. No dar crédito por invocar la propia biblioteca de referencia.

<a id="p6"></a>

### P6 · Dispositivos, compilación y distribución

Depende de las operaciones previas, M5 y M9 según el backend. Planificar por separado dispositivos, precisión mixta, perfiles, compiladores, cuantización, exportación y ejecución distribuida. Requiere hardware, versiones de drivers y entornos multinodo identificados. Verificar sincronización, comunicación, tolerancias, fallos y memoria antes de medir. No extrapolar CPU a GPU ni asumir recursos contratados.

**Cierre por contrato.** Registrar por separado API (firma, retornos, excepciones y mutación), precisión (referencia, tolerancias y casos extremos), backend (dispositivo, dtype y entorno realmente probados) y rendimiento (solo con comparación reproducible conforme a la [matriz](benchmarks/MATRIX.md)). Vincular SHA y prueba por nombre y verificar también los alias antes de acreditar la familia. No convertir un resultado de precisión en una afirmación de velocidad.

## Orden de integración

La secuencia conserva las dependencias de la pila. Cada enlace de CI corresponde al head revisado. Las colas pueden cambiar. Antes de integrar cada PR confirmar autorización del mantenedor, revisión, base y SHA vigentes. Tras integrar el anterior, apuntar el siguiente a main preservando su historia, comprobar el diff y exigir CI de esa nueva combinación. No heredar un resultado verde de otra revisión.

| PR | SHA verificado | Evidencia inicial de CI |
|---|---|---|
| [#1 · protocolos](https://github.com/SugarFreeDoNoSo/EMLX/pull/1) | 11a322652f49570d987c92b5267ae5fe1665207f | [macOS cancelado](https://github.com/SugarFreeDoNoSo/EMLX/actions/runs/51160890743), tres aprobados |
| [#2 · M3](https://github.com/SugarFreeDoNoSo/EMLX/pull/2) | 109d66cf735e4b0d2a6dfbf24ff9cfc0605e2512 | [macOS cancelado](https://github.com/SugarFreeDoNoSo/EMLX/actions/runs/51206888338), tres aprobados |
| [#3 · M7](https://github.com/SugarFreeDoNoSo/EMLX/pull/3) | 4e26f5013a3072f0e62f34f50a2fdd5deb0a71aa | [CPU](https://github.com/SugarFreeDoNoSo/EMLX/actions/runs/51372660206) y [wheel](https://github.com/SugarFreeDoNoSo/EMLX/actions/runs/51372660275) aprobados |
| [#4 · M11](https://github.com/SugarFreeDoNoSo/EMLX/pull/4) | 21fb4d01d94cefcd8c7e13ba1499dbffedd8e0d3 | [macOS en cola](https://github.com/SugarFreeDoNoSo/EMLX/actions/runs/51379382789), tres aprobados |
| [#5 · M10](https://github.com/SugarFreeDoNoSo/EMLX/pull/5) | fe52ae43a4eb7ab35ecd76dc063f8d705db344d1 | [macOS en cola](https://github.com/SugarFreeDoNoSo/EMLX/actions/runs/51381037642), tres aprobados |
| [#6 · identidad y paquetes](https://github.com/SugarFreeDoNoSo/EMLX/pull/6) | 3af5505715fc2ef2d7cb025b952a0179364d11fe | Ver [CPU](https://github.com/SugarFreeDoNoSo/EMLX/actions/runs/51381892976), [wheel](https://github.com/SugarFreeDoNoSo/EMLX/actions/runs/51381893002) y matriz nativa antes de integrar. |

Integrar al final esta revisión documental y cualquier corrección posterior con sus propios controles. Ejecutar `python scripts/check_roadmap.py` y `openspec validate --changes --strict` desde la raíz. Actualizar este registro y comprobar el SHA visible en main después de cada integración.
