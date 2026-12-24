# Primera versión experimental de CPU

[OpenSpec](../openspec/changes/add-batched-rotation/tasks.md) · [M11](batch.md) · [Protocolo T](../benchmarks/MATRIX.md)

## Identidad aprobada por el propietario

El repositorio sigue siendo EMLX. Distribución eml-recurrence, import eml_recurrence desde 0.1.1.dev6. Las versiones locales anteriores conservan su identidad histórica en sus commits. Ninguna consulta reserva un nombre. Se consultaron las páginas de proyecto, el JSON y el índice simple de PyPI.

| Distribución | JSON / simple | Import o conflicto |
|---|---|---|
| [eml](https://pypi.org/project/eml/) | [404](https://pypi.org/pypi/eml/json) / [404](https://pypi.org/simple/eml/) | [python-eml](https://pypi.org/project/python-eml/) ya usa eml |
| [emlx](https://pypi.org/project/emlx/) | 200 / 200 | Parser de correo existente |
| [emlx-rotate](https://pypi.org/project/emlx-rotate/) | [404](https://pypi.org/pypi/emlx-rotate/json) / [404](https://pypi.org/simple/emlx-rotate/) | emlx_rotate identifica la operación |
| [eml-recurrence](https://pypi.org/project/eml-recurrence/) | [404](https://pypi.org/pypi/eml-recurrence/json) / [404](https://pypi.org/simple/eml-recurrence/) | eml_recurrence, elegido por el propietario |

Para los tres nombres con 404, la página de proyecto devolvió HTTP 200 con Client Challenge. La ausencia en índices públicos no demuestra disponibilidad para registrar. PyPI normaliza puntos, guiones y guiones bajos y puede rechazar nombres reservados o confundibles. Revisar marcas y posibles imports de terceros, volver a consultar ambos registros antes de publicar. Sin relación con Apple MLX, BMLX, EMLLM ni el backend de Elixir.

## Condiciones para publicar

1. Cerrar la revisión de M7 y conservar la [validación M10](../benchmarks/training/README.md). Repetir T contra PyTorch CPU con SGD en 257 y 2049 pasos, FP64 y FP32 y semillas 2026–2028. Verificar primer gradiente, pérdida de entrenamiento y validación, τ y ω en 0, 1, 10 y 100. Exigir los umbrales de T, 100 pasos finitos y reporte de casos divergentes. GPU y modelos de lenguaje quedan fuera.
2. Confirmar la versión preliminar PEP 440 con el dueño. Alinear Cargo, metadatos, nombre del módulo nativo, import, ejemplos y pruebas. Mantener Apache-2.0 y avisos aplicables en wheel y sdist, con uso comercial sujeto a sus condiciones. Validar descripción, enlaces absolutos en PyPI, changelog, límites y versiones compatibles.
3. Propuesta de matriz inicial para CPython 3.10–3.14 estándar, cada versión en Linux manylinux x86_64, macOS arm64 y x86_64 y Windows x86_64. Confirmar soporte real de PyO3 y NumPy por versión antes de anunciarlo. Actualizar dependencias o acotar soporte explícitamente si una combinación falla. No asumir que el requisito actual >=3.10 implica wheels disponibles.
4. Fijar herramientas, Cargo.lock y SOURCE_DATE_EPOCH. Repetir builds en entornos limpios independientes, contrastar SHA256 y contenido, justificar cualquier diferencia. Reconstruir desde sdist. Validar con twine check --strict, revisar etiquetas y dependencias nativas. Instalar con pip --only-binary=:all: en entornos vacíos fuera del checkout con NumPy mínimo compatible y actual. Verificar pip check, origen, licencia, tipos, ejemplos y regresiones. Exigir CI verde en el SHA candidato y resolver cancelaciones antes de integrar PR bloqueados.
5. El propietario debe controlar cuentas verificadas y 2FA en [TestPyPI](https://test.pypi.org/) y [PyPI](https://pypi.org/). Configurar [Trusted Publishing](https://docs.pypi.org/trusted-publishers/) por registro para SugarFreeDoNoSo/EMLX, workflow confirmado y entornos protegidos distintos. Limitar id-token write al job de publicación aprobado, sin secretos en código, logs o chat. Probar primero en TestPyPI, instalar dependencias desde PyPI y el wheel de prueba solo desde TestPyPI con --no-deps. Verificar hashes y pruebas. Requerir aprobación final para subir los mismos artefactos a producción.

## Preparación de TestPyPI sin subir artefactos

Nueva comprobación del nombre elegido en PyPI y TestPyPI. Tanto el JSON como el índice simple con guion y guion bajo devolvieron 404. Ambas páginas de proyecto devolvieron Client Challenge. El import evita los espacios eml y emlx. La consulta no descarta otros paquetes que instalen el mismo módulo, nombres protegidos o marcas.

El [workflow de verificación](../.github/workflows/native-matrix.yml) compila, prueba y conserva artefactos de CI. La [matriz](../openspec/changes/add-cpu-sgd/matrix.json) especifica los 20 destinos y 40 instalaciones. Ningún job obtiene permiso OIDC ni sube al registro. La matriz sigue pendiente hasta disponer de evidencia por destino.

Una vez verificados los destinos, el propietario debe confirmar sus cuentas en ambos registros y la versión, activar 2FA y revisar los entornos protegidos. Para proyectos nuevos, usar un publicador pendiente desde las opciones de [TestPyPI](https://test.pypi.org/manage/account/publishing/) y después [PyPI](https://pypi.org/manage/account/publishing/). Valores previstos, sujetos a revisión antes de crear los workflows de publicación.

| Registro | Proyecto | Propietario / repositorio | Workflow futuro | Entorno protegido |
|---|---|---|---|---|
| Pruebas | eml-recurrence | SugarFreeDoNoSo / EMLX | stage.yml | testpypi |
| Producción | eml-recurrence | SugarFreeDoNoSo / EMLX | release.yml | pypi |

Solo el job de subida aprobado podrá intercambiar OIDC y deberá recibir artefactos verificados sin ejecutar código del PR. No introducir tokens manualmente. Tras autorización y staging, instalar NumPy primero desde PyPI, después usar pip con --index-url https://test.pypi.org/simple/ --no-deps --only-binary=:all: y versión exacta. Repetir las pruebas desde el entorno externo y comprobar los hashes antes de una decisión de producción independiente.

## GitHub Sponsors · borrador inactivo

[GitHub incluye Chile](https://docs.github.com/en/sponsors/getting-started-with-github-sponsors/about-github-sponsors) entre las regiones admitidas. La [ruta del propietario](https://github.com/sponsors/SugarFreeDoNoSo) devolvió 302 al perfil normal. No se verificó una página activa.

El dueño puede iniciar el alta personal en [Sponsors](https://github.com/sponsors), confirmar su elegibilidad y completar personalmente la verificación y los requisitos de pago y fiscales dentro de GitHub. Tras aprobación, comprobar públicamente la URL y solo entonces añadir la clave github con SugarFreeDoNoSo en .github/FUNDING.yml. Esta tarea es opcional e independiente de PyPI.

> Mantengo EMLX, una biblioteca experimental de memoria recurrente para Rust y Python bajo Apache 2.0. El patrocinio ayuda a reproducir experimentos, ampliar las pruebas de precisión y compatibilidad, documentar resultados y mantener los paquetes. Los resultados y sus limitaciones se comparten en el repositorio.

## Evidencia local dev6

Linux x86_64 con glibc, Rust 1.89.0, PyO3 0.27.2, rust-numpy 0.27.1 y Maturin 1.17.0. Cinco wheels manylinux_2_34, CPython 3.10.22, 3.11.18, 3.12.16, 3.13.18 y 3.14.11. Se verificaron los dos pines NumPy por versión de la matriz, 30 pruebas y cinco ejemplos en cada entorno nuevo. También pasó NumPy 1.26.4 en CPython 3.12. Twine estricto aceptó los cinco wheels y el sdist. Se repitieron las 24 trayectorias T con dev6 y coincidieron con dev5 en hashes de entradas, métricas G, checkpoints, mejoras y errores máximos. Tiempos excluidos de la comparación.

Dos builds limpios desde sdist en la misma ruta Linux CPython 3.12 dieron SHA256 758d80c8069f6fc538e725e6411334a22bf0d2284f8b0008abb141faa4cf6303. Falta verificar entre rutas y máquinas. Linux manylinux_2_34 no cubre el objetivo manylinux_2_28. Para reproducir desde la raíz, usar un entorno limpio con Maturin y ejecutar por intérprete.

```bash
maturin build --release --locked -i python -o dist
python scripts/verify_wheel.py dist
maturin sdist -o dist
bash scripts/rebuild-sdist.sh dist/*.tar.gz
```

## Custodia

El [cambio OpenSpec](../openspec/changes/gate-tested-artifacts/design.md) depende de la reproducibilidad Windows y de la matriz M10. El sdist canónico de Linux se comprueba dos veces. Cada destino conserva además su propia comparación de fuentes. Se instala el primer wheel del archivo canónico fuera del checkout con ambos pines de NumPy y se compara con una segunda compilación. El recibo registra el SHA de Git, el hash del sdist y el del primer wheel antes de instalar. El colector comprueba los recibos y las etiquetas de todos los destinos.

Los artefactos individuales son evidencia parcial. Solo usar el conjunto candidate del run completo, con 20 wheels, un sdist y manifest.json. Retención solicitada de 14 días. Si expira o cambia el código, repetir toda la validación. Un PR verifica el SHA de combinación de GitHub y sirve para revisión. Para distribuir se necesita una ejecución verde de la revisión aprobada en una referencia protegida, con sus demás controles verdes. Registrar URL del run, SHA completo y SHA-256 del manifiesto desde el resumen de CI por separado. No obtener el hash de confianza del propio paquete descargado.

Con CPython 3.12, packaging y PyYAML en la revisión de confianza, ejecutar desde la raíz. Descomprimir el conjunto en un directorio vacío llamado candidate. Sustituir los marcadores por los valores revisados.

```bash
python -m unittest discover -s scripts -p test_artifacts.py -v
SOURCE_SHA='<SHA_DE_LA_REVISION>'
MANIFEST_SHA='<SHA256_DEL_RESUMEN>'
python scripts/artifacts.py verify "$MANIFEST_SHA" candidate "$SOURCE_SHA"
```

Tras autorización independiente de staging, entregar solo los 21 archivos enumerados al futuro publicador de TestPyPI. Obtener una respuesta nueva del índice oficial para la versión exacta, fuera de candidate. El siguiente control local lee esa respuesta sin autenticarla por sí mismo.

```bash
VERSION='<VERSION_APROBADA>'
curl -fsS "https://test.pypi.org/pypi/eml-recurrence/$VERSION/json" -o staging.json
python scripts/artifacts.py promote-check "$MANIFEST_SHA" staging.json candidate "$SOURCE_SHA"
```

Exigir nombres, tamaños y hashes idénticos sin archivos retirados. Descargar y verificar los bytes de staging contra el manifiesto y repetir las instalaciones externas por plataforma según las condiciones anteriores. Con aprobación posterior, volver a verificar y entregar a PyPI los mismos 21 archivos originales, sin recompilar, editar o subir el manifiesto. Reconciliar también el JSON de producción. Estos comandos no publican. La plantilla de instalación de [PACKAGE.md](../PACKAGE.md) requiere una versión publicada verificada.
