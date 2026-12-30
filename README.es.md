# EMLX

Distribución **eml-recurrence**, importación `eml_recurrence`. Wheels experimentales locales. [Ejemplo](PACKAGE.md).

[Python CPU · 0.1.1.dev6](docs/python.md) · [rotate_backward](docs/backward.md) · [OpenSpec](openspec/roadmap.md) · [Batch](docs/batch.md) · [Release](docs/release.md) · [SGD](benchmarks/training/README.md)

[English](README.md) · [Hitos](ROADMAP.md) · [Diseño](docs/architecture.md) · [Colaboración](CONTRIBUTING.md) · [Apoyo](SUPPORT.md)

EMLX investiga cómo conservar información en secuencias largas. El núcleo inicial en Rust implementa una rotación amortiguada con dos componentes reales. Dos experimentos en Python sirven de referencia numérica para una futura implementación en GPU.

## Primera pregunta

¿Con qué precisión podemos seguir una oscilación lenta en FP32 durante 32.000 pasos? Para un período y un tiempo de decaimiento de 32.000, el valor real esperado al completar un ciclo es 0,367879. En una prueba de CPU la rotación alcanzó 0,367598 y una recurrencia de segundo orden matemáticamente equivalente alcanzó 0,052277.

[Consulta las condiciones y los resultados](docs/experiments.md). Las señales son sintéticas. Queda por medir el rendimiento en GPU y la calidad del modelado de lenguaje.

## Ejecutar las pruebas

Para probar el núcleo desde la raíz del repositorio, usa una versión estable reciente de Rust.

```sh
cargo test -p emlx-core --locked
```

Para ejecutar los experimentos en un entorno virtual de Python 3.12, usa los siguientes comandos.

```sh
python -m pip install -r reference/requirements.txt
python -m unittest discover -s tests -v
python reference/emlx_scan.py
python reference/emlx_memoria.py
```

El primer programa contrasta las salidas y los gradientes del cálculo por bloques con la referencia secuencial. El segundo ajusta tres modelos de cuatro parámetros y mide el error al predecir los 192 pasos posteriores a los 64 observados.

## Licencia

[Apache License 2.0](LICENSE)
