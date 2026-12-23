# M7 · Rotación en CPU

[Protocolo C](../MATRIX.md) · [Datos crudos](raw.zip) · [Resumen](summary.csv) · [Entorno](host.json)

El wheel de [M3](https://github.com/SugarFreeDoNoSo/EMLX/commit/109d66cf735e4b0d2a6dfbf24ff9cfc0605e2512) coincidió con PyTorch eager en los 36 casos y con el control compilado en ambas campañas. El error absoluto máximo observado fue cero para H, dX, dh0, dτ y dω. Primero pasaron 257 y 32 000 pasos FP32 con semilla 2026.

**El resultado depende del bucle elegido.** En eager cada paso ejecuta varias operaciones escalares desde Python. Al llevar los dos bucles a C++ sobre tensores contiguos de PyTorch se invierte la ventaja. Cambian también las asignaciones, validaciones y especialización, así que estos tiempos no aíslan el coste del despacho. El alcance se limita al operador CPU de un canal. Quedan fuera entrenamiento, GPU, PyTorch en general y decodificación con solo estado final.

## Resultados a 32 000 pasos

Milisegundos por llamada, mediana / p95 de promedios de lote. Cada columna resume por mediana los tres estadísticos por semilla de [main](main.csv). Para eager a esta longitud el divisor es uno. El total se midió directamente.

| Precisión | Fase | EMLX | PyTorch eager |
|---|---|---:|---:|
| FP32 | Forward | 0.268 / 0.302 | 623.31 / 640.75 |
| FP32 | Backward | 0.254 / 0.303 | 1484.55 / 1515.39 |
| FP32 | Total | 0.537 / 1.083 | 1969.34 / 2360.92 |
| FP64 | Forward | 0.187 / 0.206 | 616.01 / 634.76 |
| FP64 | Backward | 0.273 / 0.358 | 1271.07 / 1369.57 |
| FP64 | Total | 0.471 / 0.930 | 1888.54 / 2447.31 |

El rendimiento total por mediana de lote fue de 59.54 millones frente a 16 249 pasos/s en FP32 y 68.01 millones frente a 16 945 en FP64. En **llamadas individuales** el total EMLX fue 0.673 / 1.311 ms y 0.622 / 1.448 ms respectivamente. Eager conserva las cifras de la tabla.

[Control C++](control.cpp) registrado en PyTorch con ATen, h0 fijo y cotangente terminal cero. Sin autograd ni torch.compile. GCC 14.2, -O3, -ffp-contract=off. La compilación y carga en directorios nuevos tardaron 12.678 y 14.040 s aparte. En [la primera ejecución](compiled.csv) las medianas agrupadas totales EMLX frente a C++ fueron 0.530 frente a 0.203 ms FP32 y 0.458 frente a 0.208 ms FP64. En [la repetición](compiled2.csv) fueron 0.530 frente a 0.205 y 0.447 frente a 0.212. Las llamadas individuales de esta repetición dieron 0.608 frente a 0.307 y 0.485 frente a 0.258 ms. Comparar dentro de cada serie.

## Diseño y variación

- CPU Linux AMD EPYC 9V74, 9 CPU lógicas visibles, 10 206 448 KiB. Sin acceso al ThinkPad. Un hilo por lado, comprobación de pools, afinidad 0–5 por precisión y semilla en paralelo. Otros trabajos de la campaña compartieron máquina en CPU 6–8. La pasada principal consumió unos 1 062 s de CPU sumados. Sin alquiler externo ni tarifa documentada, coste monetario y por millón desconocidos. Medianas de inicio del intérprete con import y salida en procesos nuevos de 110 ms para EMLX y 1447 ms para torch. Se reutilizó el wheel release dev3, sin medir compilación Rust.
- N de 1, 255, 256, 257, 2049 y 32000, FP32/64, PCG64 reiniciado por caso con 2026, 2027 y 2028. Normales consecutivas para X[N] y dH[N,2]. Estado (.23, −.31), τ = −1/log(.87), ω = .43. Rotación simultánea con decaimiento, X sumado al primer componente. Coeficientes desde FP64, reducción inversa de parámetros en FP64. [Paridad](rotation.py) antes del cronómetro por grupo con norma L2 ≤ atol + rtol × norma de referencia, (1e-5, 2e-4) y (1e-10, 1e-9).
- Forward materializa H. Backward manual usa H preparado y materializa todos los gradientes. Total incluye rotate y rotate_backward públicos, o vistas NumPy de entrada y salida con ambas operaciones tensoriales, y liberación del resultado. [Vistas](views.csv) y [réplica](views2.csv) separan dos entradas (A) y tres salidas (B), sin convertir escalares ni copiar buffers.
- 10 calentamientos por lado, 30 pares por fase y semilla, 15 AB y 15 BA aleatorios. Cada JSONL guarda metadatos, hash y errores por caso, luego muestras en orden fijo A/B con orden temporal explícito. A es EMLX y B eager o el control en compiled. Cada triple contiene divisor, ns iniciales y ns totales. single usa la primera llamada de cada lado. mean divide el total, que incluye esa llamada. Las series se solapan. [Enmienda](../../openspec/changes/measure-cpu-rotation/design.md) al grupo de tamaño idéntico de C para evitar multiplicar llamadas de segundos por el divisor nativo. Calibración independiente a ≥10 ms por lado, divisor fijo después, sin garantía de duración mínima posterior.
- p95 por rango 29 de 30, ratio mediano de B/A por par, pasos/s = 1000 N / mediana en ms. Sin recortes. Si en algún lado máxima mediana entre semillas / mínima > 1.20, la comparación queda marcada inestable. De 36 combinaciones de longitud, precisión y fase, 26 agrupadas y 28 individuales fueron inestables en main, todas cortas. [Segunda ejecución](repeat.csv) de las 30 cortas con 18 y 23 inestables. [Tercera en serie](isolated.csv) en CPU 0 con 0 y 18. Las individuales cortas siguen siendo poco fiables. Consultar unstable también para controles y vistas. No combinar campañas.

## Memoria del total a 32 000 pasos

[RSS](rss.csv) en KiB en el CSV, aquí en MiB. Mediana de las medianas de tres hijos Linux por semilla. 648 procesos en toda la matriz, cada uno bifurcado tras importar solo el backend elegido y las dependencias comunes. Base antes de generar entradas, pico absoluto ru_maxrss con preparación incluida, delta respecto de base. Páginas compartidas y pools influyen en RSS.

| Motor | Tipo | Base / pico / delta MiB | Entradas / salidas B | Asignaciones | Solicitados / pico vivo B |
|---|---|---:|---:|---:|---:|
| EMLX | FP32 | 19.63 / 29.52 / 9.89 | 384016 / 384024 | 6 | 384548 / 384368 |
| eager | FP32 | 157.34 / 238.10 / 80.77 | 384016 / 384024 | 4608176 | 466727040 / 17436176 |
| EMLX | FP64 | 19.63 / 30.17 / 10.55 | 768032 / 768032 | 6 | 768556 / 768376 |
| eager | FP64 | 157.34 / 236.71 / 79.38 | 768032 / 768032 | 4224160 | 439589872 / 17692192 |

[Buffers](memory.py) lógicos con h0 y terminal implícito, dos salidas escalares FP64, sin objetos ni argumentos τ y ω. Espacio auxiliar algorítmico constante en el bucle, aparte de traza y salidas. Memray observa otra llamada tras medir RSS en el primer hijo de cada terna, 216 perfiles. Solo asignaciones interceptadas, con avisos de corrección de símbolos del asignador. Los pools Python y bibliotecas pueden ocultar operaciones. El pico vivo incluye salidas y temporales.

## Reproducción

Desde la raíz con CPython 3.12, Rust 1.89, g++, unzip y taskset. El SHA256 del wheel instalado fue ff73c7766bfc63216d1b4180cfd90fedc04113c216b6e1c864aaa8335b29d320. Una reconstrucción puede producir bytes distintos.

```bash
python -m venv .venv
source .venv/bin/activate
pip install numpy==2.3.5 threadpoolctl==3.8.0 memray==1.21.0 ninja==1.13.2 lizard==1.26.2 maturin==1.17.0
pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
maturin build --locked --release -i python
pip install target/wheels/*.whl
cd benchmarks/native
unzip raw.zip
python report.py
python -m unittest -v test_campaign
```

SHA256 de raw.zip 699479646451b6d1c92af944d01af8ac5d977fea5d9fb007c0cf3e91e9bf9722. report.py comprueba además el error cero de este archivo. Para nuevas mediciones usar un checkout separado sin descomprimir raw.zip, el mismo entorno y estos comandos desde benchmarks/native. Adaptar afinidad si hace falta. analyze.py conserva el criterio de aceptación de la campaña sin exigir igualdad exacta en otras máquinas.

```bash
set -e
taskset -c 0 python rotation.py
taskset -c 8 python manifest.py > host.json
bash run.sh main
taskset -c 6 bash rss.sh rss
bash run.sh repeat 2049 257 256 255 1
for suffix in '' 2; do
  taskset -c 7 python compiled.py > "compiled${suffix}.jsonl"
  taskset -c 8 python adapters.py > "views${suffix}.jsonl"
done
taskset -c 0 bash isolated.sh isolated
python analyze.py main rss repeat isolated compiled*.jsonl views*.jsonl
python -m unittest -v test_campaign
```
