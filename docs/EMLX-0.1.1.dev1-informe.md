# EMLX · informe del hito CPU 0.1.1.dev1

El wheel se instaló y ejecutó en un venv nuevo desde un directorio temporal externo. El paquete y la extensión .so se importaron con python -I desde site-packages. pip check aprobó las dependencias. Se verificaron la versión de distribución y del módulo, el campo License-Expression Apache-2.0 y la presencia de LICENSE. El ejemplo público funcionó.

## Procedencia y alcance

Fuente EMLX-0.1.0-source.zip, git archive 8ae8c01d7c35c3a1e530cc2f018c74862f4bbd70. SHA-256 verificado 94568926f8e9e23b6c9d4b8656a552b9ff49eadc3a3453ca5d7e84ab92dd77bc. Se mantiene el núcleo 0.1.0. Solo benchmarks/ procede del ZIP complementario con SHA-256 62da13b5cf7a8a3ed4826d93b74a46161c08aa34f30190249e91c41bc0dbbeb4. Se dividió paired_case para reducir complejidad y se conservaron los resultados históricos. No se ejecutó PyTorch.

CPU informada por /proc/cpuinfo AMD EPYC 9V74 80-Core Processor, Linux x86-64. Rust y Cargo 1.89.0, PyO3 0.25.1, rust-numpy 0.25.0, Maturin 1.17.0. CPython 3.12.16, NumPy 2.5.5 en el entorno limpio. Referencias con NumPy 2.3.5 y SciPy 1.17.0.

Wheel emlx_local_lab-0.1.1.dev1-cp312-cp312-manylinux_2_34_x86_64.whl. SHA-256 e0d24b8a1d693fd7e49ab2ae2ba8631b5816d2e0cefa7e3f5190b9358226c5b0.

## Error absoluto máximo de la componente real

Entrada nula, estado (1,0), q=exp(−1/4096), a=q cos(w), b=q sin(w). Se actualizaron ambos componentes desde el estado anterior. Comparación con exp(−n/4096) cos(n w) en todos los pasos n=1…32768.

| w en radianes/paso | FP32 | FP64 |
|---|---:|---:|
| 2π/16 | 2.833e-5 | 8.402e-14 |
| 0.0005 | 3.280e-5 | 4.996e-15 |
| 0 | 4.435e-5 | 1.221e-15 |
| Umbral estricto | 1e-4 | 1e-11 |

Con 1001 muestras de semilla 42 y estado inicial (1,−2), la referencia compleja independiente dio diferencias máximas de 6.1483e-7 y 0 en ambas componentes para FP32 y FP64 respectivamente. La continuidad entre fragmentos fue exacta. La prueba Rust original de 32000 pasos también pasó. Estos límites se refieren a los casos ensayados.

## Controles locales

- OpenSpec 2.4.2 en modo estricto, rustfmt y Clippy sin advertencias.
- Tres pruebas Rust y un doctest en debug y release. Tres pruebas de referencia Python. Siete de integración, incluidas formas, arrays vacíos, tipo, alineación, strides y parámetros inválidos.
- Lizard 1.26.2 midió 60 funciones Rust y Python, máximo 8. La CI falla con CCN ≥ 10.
- Se definió CI y entrega de artefacto para GitHub. No se ejecutó en GitHub. Sin registros, remotos ni AWS. No se probaron otros sistemas, versiones de Python o arquitecturas. Sin autograd, entrenamiento ni GPU en la extensión.

Para reproducir, seguir docs/python.md y scripts/check-wheel.sh en el ZIP. El siguiente hito es revisar la API pública y la interoperabilidad de NumPy antes de gradientes o comparativas.

## Registro del entorno temporal

```text
No broken requirements found.
test_chunks (test_rotation.WheelTests.test_chunks) ... ok
test_complex_reference (test_rotation.WheelTests.test_complex_reference) ... ok
test_edges (test_rotation.WheelTests.test_edges) ... ok
test_input_errors (test_rotation.WheelTests.test_input_errors) ... ok
test_install (test_rotation.WheelTests.test_install) ... ok
test_memory (test_rotation.WheelTests.test_memory) ... ok
test_parameters (test_rotation.WheelTests.test_parameters) ... ok

----------------------------------------------------------------------
Ran 7 tests in 0.027s

OK
<class 'numpy.float32'> complex reference max abs 6.148267561734144e-07
<class 'numpy.float64'> complex reference max abs 0.0
<venv>/lib/python3.12/site-packages/emlx_local_lab/__init__.py
<venv>/lib/python3.12/site-packages/emlx_local_lab/_native.cpython-312-x86_64-linux-gnu.so
emlx-local-lab 0.1.1.dev1 Apache-2.0 3.12.16 (main, Dec  8 2026, 22:30:23) [Clang 23.1.3 ] 2.5.5
<class 'numpy.float32'> 0.39269908169872414 max abs 2.832908565619796e-05 last 0.00033567182 0.00033546262790251185
<class 'numpy.float32'> 0.0005 max abs 3.280189098711639e-05 last -0.00026147364 -0.00026168053491712505
<class 'numpy.float32'> 0 max abs 4.435132044239287e-05 last 0.00033513512 0.00033546262790251185
<class 'numpy.float64'> 0.39269908169872414 max abs 8.401612738850872e-14 last 0.0003354626279028711 0.00033546262790251185
<class 'numpy.float64'> 0.0005 max abs 4.9960036108132044e-15 last -0.00026168053491715834 -0.00026168053491712505
<class 'numpy.float64'> 0 max abs 1.2212453270876722e-15 last 0.0003354626279025122 0.00033546262790251185
[[0.923654   0.38259003]
 [0.70676166 0.70676166]
 [0.38240328 0.92320323]
 [0.         0.99902403]]
```
