# EMLX vs PyTorch: primera prueba CPU
Fuente EMLX 0.1.0, 8ae8c01d7c35c3a1e530cc2f018c74862f4bbd70.
Desde la carpeta emlx, con Python 3.12 y un entorno aislado:
```sh
python -m pip install numpy==2.3.5
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python benchmarks/compare_torch_cpu.py
# RSS (solo Linux):
python benchmarks/measure_peak_rss.py emlx
python benchmarks/measure_peak_rss.py torch
```
Se usan los mismos coeficientes, entradas, gradiente aguas arriba, semilla, estado inicial y precisión nominal. EMLX ejecuta su referencia NumPy por bloques con gradiente manual y reducciones FP64; PyTorch ejecuta la recurrencia secuencial en eager con autograd. Se cronometra cálculo de salidas y gradientes, incluida la preparación de cada ejecución, con calentamiento y siete repeticiones en orden alternado a un hilo. No hay paso del optimizador ni entrenamiento de un LLM.
Los resultados miden estas dos implementaciones, no los límites de PyTorch, ni un backend Rust, ni GPU, ni el ThinkPad. El RSS es pico del proceso Linux en ejecuciones separadas; incluye imports y sus runtimes. Siguiente control: implementar el mismo scan por bloques en PyTorch para separar estrategia algorítmica de coste de framework.

## Control pareado: mismo algoritmo y gradiente
```sh
python benchmarks/compare_same_scan_cpu.py
python benchmarks/compare_same_scan_cpu.py --label repeat
```
Misma recurrencia y gradiente analítico por bloques de 256, sumas de parámetros FP64,
entradas y semilla idénticas, 1 hilo y 10 pares con orden balanceado y aleatorizado.
Se calientan ambas implementaciones. Los tensores de entrada se preparan antes de medir
y PyTorch ejecuta en modo de inferencia (sin registrar autograd). Se mide forward y
gradiente manual; no hay optimizador ni modelo completo. El volteo de ejes puede generar
copias en PyTorch donde NumPy usa vistas; es una diferencia de implementación incluida
en los tiempos y no está aislada. El FP64 es una segunda condición de control.
Los dos archivos pareados contienen las mediciones crudas por repetición. Los archivos
anteriores corresponden a la comparación no equivalente con PyTorch serial/autograd.
No se mide Rust, GPU, ThinkPad ni entrenamiento de un LLM.
