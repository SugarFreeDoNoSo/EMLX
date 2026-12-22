# EMLX · contrato Python 0.1.1.dev2

Se conservó la única operación pública rotate y la aritmética de emlx-core 0.1.0. El árbol inicial coincidió archivo por archivo con el ZIP dev1, SHA-256 bacb393010ab928cfe8934eb90ba56e749135408d4dffd8517b983bcde8cb5fc. El nuevo paquete provisional emlx-local-lab sigue bajo Apache-2.0.

La última fila de una salida se acepta directamente como estado inicial. Se verificó igualdad exacta al fragmentar 4097 muestras FP32 y FP64 con bloques vacíos y unitarios. El resultado es independiente y admite escritura. La entrada puede ser de solo lectura. Se rechazan las máscaras y se endurecieron las comprobaciones de tipos escalares. La guía docs/python.md detalla los errores y la migración.

## Reproducción local

AMD EPYC 9V74, Linux x86-64, CPython 3.12.16. Rust/Cargo 1.89.0, PyO3 0.25.1, rust-numpy 0.25.0, Maturin 1.17.0. Wheel cp312 manylinux_2_34_x86_64, SHA-256 aade4a4c5de0c73d10e88322dbba394db4ab268d7d8851309e4c961f39f3d0fe.

| Verificación | Resultado |
|---|---|
| OpenSpec 2.4.2 estricto | 2 cambios válidos |
| Rust | rustfmt, Clippy, 3 pruebas y 1 doctest en debug y release |
| Referencia NumPy 2.3.5 y SciPy 1.17.0 | 3 pruebas aprobadas |
| Lizard 1.26.2 | Máximo 8 entre 70 funciones, límite estricto menor que 10 |
| mypy 1.18.2 estricto | Paquete, cliente tipado y ejemplo por bloques aprobados |
| NumPy 1.26.4 y 2.5.5 | 15 pruebas y 2 ejemplos por instalación independiente |

Ambos entornos se crearon fuera del checkout y ejecutaron Python con -I. Se verificaron rutas de importación, versión, licencia, dependencias y tipos. Las seis series de 32768 pasos por entorno frente a exp(−n/4096) cos(nω) mantuvieron errores absolutos máximos de 4.4352e−5 en FP32 y 8.402e−14 en FP64, redondeados hacia arriba. Los registros siguientes incluyen los valores por frecuencia.

El workflow de GitHub quedó definido y se comprobó localmente la secuencia de operaciones. No hubo ejecución remota, publicación, AWS ni pruebas de rendimiento. Otras versiones de Python y plataformas quedan sin verificar. Autograd, entrenamiento y GPU siguen fuera del paquete.

## Evidencia de instalación
~~~text
No broken requirements found.
test_bad_scalars (test_contract.ContractTests.test_bad_scalars) ... ok
test_bad_states (test_contract.ContractTests.test_bad_states) ... ok
test_empty_and_single_chunks (test_contract.ContractTests.test_empty_and_single_chunks) ... ok
test_mask_and_dtype (test_contract.ContractTests.test_mask_and_dtype) ... ok
test_ownership (test_contract.ContractTests.test_ownership) ... ok
test_propagation (test_contract.ContractTests.test_propagation) ... ok
test_public_surface (test_contract.ContractTests.test_public_surface) ... ok
test_state_containers (test_contract.ContractTests.test_state_containers) ... ok
test_chunks (test_rotation.WheelTests.test_chunks) ... ok
test_complex_reference (test_rotation.WheelTests.test_complex_reference) ... ok
test_edges (test_rotation.WheelTests.test_edges) ... ok
test_input_errors (test_rotation.WheelTests.test_input_errors) ... ok
test_install (test_rotation.WheelTests.test_install) ... ok
test_memory (test_rotation.WheelTests.test_memory) ... ok
test_parameters (test_rotation.WheelTests.test_parameters) ... ok

----------------------------------------------------------------------
Ran 15 tests in 0.020s

OK
<class 'numpy.float32'> complex reference max abs 6.148267561734144e-07
<class 'numpy.float64'> complex reference max abs 0.0
<venv>/lib/python3.12/site-packages/emlx_local_lab/__init__.py
<venv>/lib/python3.12/site-packages/emlx_local_lab/_native.cpython-312-x86_64-linux-gnu.so
emlx-local-lab 0.1.1.dev2 Apache-2.0 3.12.16 (main, Dec  8 2026, 22:30:23) [Clang 23.1.3 ] 1.26.4
<class 'numpy.float32'> 0.39269908169872414 max abs 2.832908565619796e-05 last 0.00033567182 0.0003354626279025118
<class 'numpy.float32'> 0.0005 max abs 3.280189098711639e-05 last -0.00026147364 -0.000261680534917125
<class 'numpy.float32'> 0 max abs 4.435132044239287e-05 last 0.00033513512 0.0003354626279025118
<class 'numpy.float64'> 0.39269908169872414 max abs 8.401612738850872e-14 last 0.0003354626279028711 0.0003354626279025118
<class 'numpy.float64'> 0.0005 max abs 4.9404924595819466e-15 last -0.00026168053491715834 -0.000261680534917125
<class 'numpy.float64'> 0 max abs 1.2212453270876722e-15 last 0.0003354626279025122 0.0003354626279025118
[[0.923654   0.38259003]
 [0.70676166 0.70676166]
 [0.38240328 0.92320323]
 [0.         0.99902403]]
Final state [27.457357   5.8304687]
Success: no issues found in 2 source files
~~~
~~~text
No broken requirements found.
test_bad_scalars (test_contract.ContractTests.test_bad_scalars) ... python/tests/test_contract.py:59: DeprecationWarning: The 'generic' unit for NumPy timedelta is deprecated, and will raise an error in the future. This includes implicit conversion of bare integers (e.g. `+ 1`). Please use a specific unit instead.
  for value in (True, np.bool_(True), 1j, np.complex64(1), "1", np.array(1), np.timedelta64(1)):
ok
test_bad_states (test_contract.ContractTests.test_bad_states) ... ok
test_empty_and_single_chunks (test_contract.ContractTests.test_empty_and_single_chunks) ... ok
test_mask_and_dtype (test_contract.ContractTests.test_mask_and_dtype) ... ok
test_ownership (test_contract.ContractTests.test_ownership) ... ok
test_propagation (test_contract.ContractTests.test_propagation) ... ok
test_public_surface (test_contract.ContractTests.test_public_surface) ... ok
test_state_containers (test_contract.ContractTests.test_state_containers) ... ok
test_chunks (test_rotation.WheelTests.test_chunks) ... ok
test_complex_reference (test_rotation.WheelTests.test_complex_reference) ... ok
test_edges (test_rotation.WheelTests.test_edges) ... ok
test_input_errors (test_rotation.WheelTests.test_input_errors) ... ok
test_install (test_rotation.WheelTests.test_install) ... ok
test_memory (test_rotation.WheelTests.test_memory) ... ok
test_parameters (test_rotation.WheelTests.test_parameters) ... ok

----------------------------------------------------------------------
Ran 15 tests in 0.045s

OK
<class 'numpy.float32'> complex reference max abs 6.148267561734144e-07
<class 'numpy.float64'> complex reference max abs 0.0
<venv>/lib/python3.12/site-packages/emlx_local_lab/__init__.py
<venv>/lib/python3.12/site-packages/emlx_local_lab/_native.cpython-312-x86_64-linux-gnu.so
emlx-local-lab 0.1.1.dev2 Apache-2.0 3.12.16 (main, Dec  8 2026, 22:30:23) [Clang 23.1.3 ] 2.5.5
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
Final state [27.457357   5.8304687]
Success: no issues found in 2 source files
~~~
