# Benchmarks de EMLX

La [campaña M7](native/README.md) mide el operador Rust de M3 frente a PyTorch en CPU según la [matriz](MATRIX.md) de [la hoja de ruta](../ROADMAP.md).

## Controles históricos

Los datos descritos a continuación son controles históricos de CPU sobre el scan escalar de segundo orden de [la referencia NumPy](../reference/emlx_scan.py), basado en EMLX 0.1.0, archivo de origen `8ae8c01d7c35c3a1e530cc2f018c74862f4bbd70`.

| Evidencia disponible | Diseño | Alcance |
|---|---|---|
| [Primera comparación](results-cpu.json) | NumPy por bloques y gradiente manual frente a PyTorch eager secuencial con autograd. 257 y 2049 pasos × 32 canales, FP32 y FP64, 7 repeticiones alternadas. | Los 4 casos pasan su control numérico. Cambian algoritmo y motor de gradientes. |
| [Memoria](results-rss.jsonl) | Dos procesos Linux, 2049 pasos × 32 canales FP32. | RSS inicial y pico en KiB. Incluye imports y runtimes. |
| [Pares iniciales](results-paired-cpu.json) y [repetición](results-paired-repeat.json) | Ambos usan bloques de 256 y gradiente manual con reducciones FP64. 2049 × 32 y 32000 × 128, FP32 y FP64. | En cada archivo pasan 4/4 casos con 10 pares por caso. Se conservan las muestras individuales. |

El control pareado usa un hilo, dos calentamientos y orden balanceado aleatorio con semilla 2026. Los tensores se preparan antes del cronómetro. Se miden juntos forward y gradiente manual. PyTorch usa modo de inferencia. Invertir un eje puede copiar datos donde NumPy usa vistas. Los resultados no estiman el rendimiento de la rotación Rust, un optimizador, una GPU ni un modelo de lenguaje.

## Reproducción histórica opcional

Desde la raíz, en un entorno aislado de Python 3.12. Las versiones son las registradas en los archivos. Comprobar disponibilidad para la plataforma antes de instalar. Los scripts imprimen resultados. Guardar nuevas salidas por separado para preservar el registro original.

```sh
python -m pip install numpy==2.3.5
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python benchmarks/compare_torch_cpu.py
# Solo Linux
python benchmarks/measure_peak_rss.py emlx
python benchmarks/measure_peak_rss.py torch
python benchmarks/compare_same_scan_cpu.py
python benchmarks/compare_same_scan_cpu.py --label repeat
```

Los scripts actuales conservan los cálculos históricos. En dev1 se separaron funciones de paridad y muestreo. Para interpretar los errores previos, consultar también los [experimentos de referencia](../docs/experiments.md).
