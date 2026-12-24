# Catálogo de API Python para EMLX

[Prioridades P1–P6](../../ROADMAP.md#superficie-pública-de-python) · [Métricas por categoría](metrics.csv) · [Fuentes y módulos](sources.json) · [Relaciones entre nombres](aliases.csv.gz)

La base del inventario compara la superficie Python con eml-recurrence dev6 de [89d8002e](https://github.com/SugarFreeDoNoSo/EMLX/commit/89d8002ed40f68a4e07f7b53073b7d325a1d2ea7). Cubre todos los registros del dominio Python de los tres inventarios fijados. Documentación, exportaciones y objetos disponibles en ejecución son conjuntos distintos. Las cifras no demuestran que se haya descubierto cada función pública posible.

## Lectura rápida

| CSV comprimido | Registros py | Nombres invocables documentados | Familias documentadas | Familias ampliadas | Sin resolver entre representantes | Completas | Parciales |
|---|---:|---:|---:|---:|---:|---:|---:|
| [NumPy](numpy.csv.gz) | 2695 | 2247 | 2065 | 2266 | 133 | 0 | 1 |
| [SciPy](scipy.csv.gz) | 4666 | 4025 | 4004 | 7050 | 0 | 0 | 0 |
| [PyTorch](torch.csv.gz) | 5982 | 4528 | 4048 | 7407 | 24 | 0 | 4 |
| Total | 13343 | 10800 | 10117 | 16723 | 157 | 0 | 5 |

16 718 familias pendientes. En esta rama, [la suma P1](../add.md) cubre parcialmente numpy.add, torch.add y torch.Tensor.add. Los alias no reciben esa evidencia. Las otras dos parciales son la clase torch.optim.SGD y su método step. La [prueba de M10](../../python/tests/test_training.py) y sus [trayectorias](../../benchmarks/training/README.md) demuestran únicamente la regla sin momentum para dos parámetros de una rotación. No existe compatibilidad con la clase, grupos arbitrarios, su estado ni la interfaz step de PyTorch. La API de arrays pertenece a NumPy y validar contra otra biblioteca no implementa su API. Por ello el numerador de paridad completa es cero.

## Consultar sin instalar las bibliotecas

Desde la raíz, con Python 3.12 y biblioteca estándar. Los comandos imprimen JSON por línea. El argumento normal filtra por prefijo sensible a mayúsculas. --aliases requiere un nombre exacto y devuelve el grupo completo. Los CSV se pueden descomprimir con gzip y abrir como UTF-8.

```bash
python scripts/api_catalog/query.py torch.optim.SGD.step
python scripts/api_catalog/query.py numpy.absolute --aliases
python scripts/api_catalog/query.py scipy.stats.norm.pdf
python scripts/api_catalog/query.py --library torch --category distributed --unique
python scripts/api_catalog/query.py --status parcial --unique
python -m unittest discover -s scripts/api_catalog -v
```

Cada fila contiene library, version, name, kind, origin, role, source, resolved, scope, canonical, aliases, counted, category, phase, milestone, status, equivalent, reason, evidence y los cuatro ejes api, precision, backend y performance. Los campos vacíos de equivalencia y evidencia indican que no hay correspondencia ni pruebas acreditadas. Los ejes unverified se refieren al contrato completo. No niegan las pruebas acotadas de M10 y P1.

- **Documentado.** scope=documented incluye funciones, métodos, clases, excepciones y datos o atributos invocables. El rol Sphinx se conserva incluso si el tipo cambia, por ejemplo numpy.add es una ufunc registrada como dato. Se incluyen los métodos especiales documentados y los métodos de resultados públicos de scipy.stats._result_classes. Una ruta documentada no resuelta sigue contándose si el rol declara un invocable.
- **Ampliación.** scope=supplement incorpora objetos invocables de __all__ en módulos indexados cargados y métodos públicos definidos en las clases descubiertas. También añade métodos heredados de distribuciones scipy.stats, distinguiendo receptores como norm y gamma. No expande la tabla repetida de métodos en constructores Tensor heredados por dtype de PyTorch. Los métodos explícitamente documentados permanecen. No se invoca la función catalogada para determinar su semántica.
- **Contexto.** context, internal y foreign se conservan con motivo no_aplicable al denominador. Incluyen módulos, propiedades, atributos no invocables, rutas de implementación con guion bajo simple, referencias externas o nombres sin calificar. La convención de privacidad es una heurística. Revisar los casos documentados con guion bajo antes de decidir su destino. No se eliminan del archivo.
- **Alias.** canonical designa un representante estable dentro del corte. aliases indica los demás nombres del grupo. aliases.csv.gz conserva las aristas, no todas las combinaciones transitivas. Se agrupan por identidad en la misma biblioteca y entorno, referencia Sphinx compatible, declaración explícita de alias en docstring o cualificación de ndpointer. Un método conserva la identidad de su receptor. El criterio prefiere nombres documentados, referencias señaladas y después nombres cortos. Un representante no prescribe el nombre recomendado por el proyecto original. Sin evidencia de alias se mantienen contratos distintos. No se deduplican firmas similares entre bibliotecas. La identidad puede depender de la plataforma.
- **Métricas.** documented y supplement cuentan nombres. doc_unique y unique cuentan representantes documentados y ampliados respectivamente. Solo counted=1 suma al denominador ampliado. missing registra representantes sin resolución local. coverage es implementada / unique, sin crédito por parciales, y n/a donde no hay candidatos. ALL resume cada biblioteca. Cada grupo recibe una categoría y fase primaria por reglas de namespace y operación en [policy.py](../../scripts/api_catalog/policy.py). Son decisiones de planificación revisables. El nombre original conserva el namespace exacto para consultas adicionales.

## Fuentes, reproducción y límites

- [NumPy 2.3](https://numpy.org/doc/2.3/objects.inv), wheel 2.3.0.
- [SciPy 1.16.2](https://docs.scipy.org/doc/scipy-1.16.2/objects.inv), wheel 1.16.2.
- [PyTorch 2.8](https://docs.pytorch.org/docs/2.8/objects.inv), wheel 2.8.0+cpu del índice oficial.

Los sitios de NumPy y PyTorch identifican la serie menor. El hash fija el contenido exacto, sin suponer coincidencia de cada parche. [sources.json](sources.json) reconcilia todos los roles y registra módulos solicitados, omitidos o con errores. Las etiquetas y páginas std, las interfaces C y C++ y las guías de texto sin objeto Python indexado no se tratan como funciones Python. Las rutas privadas y dependencias opcionales pueden esconder alias. No hay garantía de exhaustividad sobre APIs dinámicas, sobrecargas individuales, métodos heredados sin ficha propia, plugins, extensiones de hardware o símbolos fuera de las fuentes fijadas.

Los 133 representantes no resueltos de NumPy corresponden a distutils (128, ausente de este wheel en Python 3.12) y cinco protocolos numpy.class. Los 24 de PyTorch incluyen TensorBoard (19), integración con etcd (4) y una entrada de caché CUDA. Se conserva su documentación. Un cero de faltantes en SciPy solo indica resolución local de los representantes contados.

Entorno de referencia Linux x86_64, CPython 3.12.16. Usar curl y un venv limpio separado del paquete. El [generador](../../scripts/api_catalog/build.py) verifica los SHA256 antes de analizar los índices. Rechaza cambios y versiones distintas. Si un sitio sustituye un índice, usar una copia de igual hash o revisar explícitamente la nueva fuente y sus diferencias. Los destinos del caché se llaman numpy.inv, scipy.inv y torch.inv.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r scripts/api_catalog/requirements.txt
python -m pip install --no-deps torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu
python scripts/api_catalog/build.py --cache .venv/inventories --out .venv/rebuilt
API_INVENTORIES=.venv/inventories python -m unittest discover -s scripts/api_catalog -v
for f in .venv/rebuilt/*; do cmp "$f" "docs/api/$(basename "$f")"; done
```

La regeneración compara nombres, roles y enlaces con los índices. Los tests offline comprueban conteos y coherencia local. La compresión puede variar entre versiones de zlib. Para actualizar, revisar primero los diffs de nombres, alias, candidatos, clasificación y evidencia. Mantener la planificación en [ROADMAP.md](../../ROADMAP.md), sin duplicar el estado en otro roadmap.
