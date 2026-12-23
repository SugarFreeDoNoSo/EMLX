# Primera versión experimental de CPU

[OpenSpec](../openspec/changes/add-batched-rotation/tasks.md) · [M11](batch.md) · [Protocolo T](../benchmarks/MATRIX.md)

## Identidad pendiente de aprobación

emlx-local-lab 0.1.1.dev4 es interno. Ninguna consulta reserva un nombre. Se consultaron las páginas de proyecto, el JSON y el índice simple de PyPI.

| Distribución | JSON / simple | Import propuesto o conflicto |
|---|---|---|
| [eml](https://pypi.org/project/eml/) | [404](https://pypi.org/pypi/eml/json) / [404](https://pypi.org/simple/eml/) | [python-eml](https://pypi.org/project/python-eml/) ya usa eml |
| [emlx](https://pypi.org/project/emlx/) | 200 / 200 | Parser de correo existente |
| [emlx-rotate](https://pypi.org/project/emlx-rotate/) | [404](https://pypi.org/pypi/emlx-rotate/json) / [404](https://pypi.org/simple/emlx-rotate/) | emlx_rotate identifica la operación |
| [eml-recurrence](https://pypi.org/project/eml-recurrence/) | [404](https://pypi.org/pypi/eml-recurrence/json) / [404](https://pypi.org/simple/eml-recurrence/) | eml_recurrence deja margen para otras recurrencias |

Para los tres nombres con 404, la página de proyecto devolvió HTTP 200 con Client Challenge. La ausencia en índices públicos no demuestra disponibilidad para registrar. PyPI normaliza puntos, guiones y guiones bajos y puede rechazar nombres reservados o confundibles. Confirmar nombre de distribución e import con el propietario, revisar marcas y posibles imports de terceros, volver a consultar ambos registros antes de publicar. Sin relación con Apple MLX, BMLX, EMLLM ni el backend de Elixir.

## Condiciones para publicar

1. Cerrar la revisión de M7 y validar M10. Repetir T contra PyTorch CPU con SGD en 257 y 2049 pasos, FP64 y FP32 y semillas 2026–2028. Verificar primer gradiente, pérdida de entrenamiento y validación, τ y ω en 0, 1, 10 y 100. Exigir los umbrales de T, 100 pasos finitos y reporte de casos divergentes. GPU y modelos de lenguaje quedan fuera.
2. Confirmar la versión preliminar PEP 440 con el dueño. Alinear Cargo, metadatos, nombre del módulo nativo, import, ejemplos y pruebas. Mantener Apache-2.0 y avisos aplicables en wheel y sdist, con uso comercial sujeto a sus condiciones. Validar descripción, enlaces absolutos en PyPI, changelog, límites y versiones compatibles.
3. Propuesta de matriz inicial para CPython 3.10–3.14 estándar, cada versión en Linux manylinux x86_64, macOS arm64 y x86_64 y Windows x86_64. Confirmar soporte real de PyO3 y NumPy por versión antes de anunciarlo. Actualizar dependencias o acotar soporte explícitamente si una combinación falla. No asumir que el requisito actual >=3.10 implica wheels disponibles.
4. Fijar herramientas, Cargo.lock y SOURCE_DATE_EPOCH. Repetir builds en entornos limpios independientes, contrastar SHA256 y contenido, justificar cualquier diferencia. Reconstruir desde sdist. Validar con twine check --strict, revisar etiquetas y dependencias nativas. Instalar con pip --only-binary=:all: en entornos vacíos fuera del checkout con NumPy mínimo compatible y actual. Verificar pip check, origen, licencia, tipos, ejemplos y regresiones. Exigir CI verde en el SHA candidato y resolver cancelaciones antes de integrar PR bloqueados.
5. El propietario debe controlar cuentas verificadas y 2FA en [TestPyPI](https://test.pypi.org/) y [PyPI](https://pypi.org/). Configurar [Trusted Publishing](https://docs.pypi.org/trusted-publishers/) por registro para SugarFreeDoNoSo/EMLX, workflow confirmado y entornos protegidos distintos. Limitar id-token write al job de publicación aprobado, sin secretos en código, logs o chat. Probar primero en TestPyPI, instalar dependencias desde PyPI y el wheel de prueba solo desde TestPyPI con --no-deps. Verificar hashes y pruebas. Requerir aprobación final para subir los mismos artefactos a producción.

## GitHub Sponsors · borrador inactivo

[GitHub incluye Chile](https://docs.github.com/en/sponsors/getting-started-with-github-sponsors/about-github-sponsors) entre las regiones admitidas. La [ruta del propietario](https://github.com/sponsors/SugarFreeDoNoSo) devolvió 302 al perfil normal. No se verificó una página activa.

El dueño puede iniciar el alta personal en [Sponsors](https://github.com/sponsors), confirmar su elegibilidad y completar personalmente la verificación y los requisitos de pago y fiscales dentro de GitHub. Tras aprobación, comprobar públicamente la URL y solo entonces añadir la clave github con SugarFreeDoNoSo en .github/FUNDING.yml. Esta tarea es opcional e independiente de PyPI.

> Mantengo EMLX, una biblioteca experimental de memoria recurrente para Rust y Python bajo Apache 2.0. El patrocinio ayuda a reproducir experimentos, ampliar las pruebas de precisión y compatibilidad, documentar resultados y mantener los paquetes. Los resultados y sus limitaciones se comparten en el repositorio.
