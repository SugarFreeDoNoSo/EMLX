# M3 · gradiente explícito de rotate

[Hoja de ruta](../ROADMAP.md)

Desde dev3, [rotate](python.md) admite un cálculo inverso separado en CPU. Usa la traza original y los mismos parámetros y estado inicial. El llamador conserva estos datos sin modificarlos entre llamadas. La operación carece de un registro automático del grafo.

```python
import numpy as np
from eml_recurrence import rotate, rotate_backward

x = np.array([0.3, 0.6, -0.2], dtype=np.float64)
h = rotate(x, tau=4, omega=0.43)
# L = 0.5 * sum(h**2), por lo que la derivada local es h.
g = rotate_backward(h, h, tau=4, omega=0.43)
print(g.dx, g.dinitial, g.dtau, g.domega)
```

## Contrato

`rotate_backward(states, grad, *, tau, omega, initial=(0., 0.), terminal=(0., 0.))` devuelve `RotationGrad`. Los argumentos states y grad tienen forma (N, 2), dtype nativo idéntico float32 o float64 y memoria alineada y contigua en C. Se admiten arrays de solo lectura. Se rechazan máscaras, tipos incompatibles y precisiones mezcladas con TypeError. Formas o disposición incorrectas, tau no positivo o no finito y omega no finito producen ValueError, incluso con N=0. Las dos parejas siguen las reglas de initial en la [guía NumPy](python.md).

| Campo | Resultado |
|---|---|
| dx | Derivada de las N entradas reales, vector del dtype de states |
| dinitial | Derivada de las dos componentes del estado entrante, mismo dtype |
| dtau, domega | Escalares Python con acumulación FP64 para ambos parámetros compartidos |

El tiempo crece linealmente. Se reutiliza la traza sin recalcularla y se reserva espacio lineal para dx. El resto del estado de trabajo es constante. No se comprueba que los valores de la traza correspondan a los parámetros suministrados. Igual que en forward, los valores no finitos de los datos se propagan según IEEE.

## Frontera de bloques

grad contiene la contribución local de cada fila. terminal es la derivada adicional de la pérdida posterior respecto al estado saliente. Si la pérdida solo depende de la última fila, usa su derivada en grad[-1] **o** en terminal con grad a cero. Incluirla en ambos lugares duplica esa contribución.

Recorre los bloques en sentido inverso. Pasa el dinitial del bloque siguiente como terminal del actual, suma dtau y domega y concatena dx en orden temporal. Un bloque vacío conserva terminal en la precisión de la traza, devuelve dx vacío y dos ceros escalares. [Ejemplo ejecutable](../examples/backward.py).

## Derivación

Sea A la matriz con filas (a,−b) y (b,a) y sea (x,y) el estado anterior a una fila. Con (u,v) igual a la derivada local más la cotangente recibida, dx de esa fila es u. Acumular da += ux + vy y db += vx − uy. La cotangente que pasa a la fila anterior es (au + bv, av − bu). Tras el recorrido, dτ = (a da + b db)/τ² y dω = a db − b da. En FP32 se usan los coeficientes redondeados de forward y se deriva la recurrencia continua, sin modelar la discontinuidad del redondeo.

## Evidencia local de dev3

[Protocolo G](../benchmarks/MATRIX.md) en Linux x86-64, AMD EPYC 9V74, CPython 3.12.16, Rust 1.89.0 y Maturin 1.17.0. Dos entornos nuevos fuera del proyecto con NumPy 1.26.4 y 2.5.5 pasaron 23 pruebas cada uno y los ejemplos. El wheel incluye únicamente la dependencia de ejecución NumPy. El chequeo independiente con NumPy 2.3.5 y PyTorch 2.16.0+cpu se ejecutó aparte.

El [control de diferencias centrales](../python/tests/test_backward.py) en FP64 dio una diferencia absoluta máxima de 1.89530e-8 para entradas, estado y parámetros. Se comprobaron todos los elementos hasta N=5 y una selección con extremos y fronteras para secuencias mayores. El control escalar de cinco pasos comprobó la semilla de cola (1.002256262395655, −0.372762610986249) con tolerancia absoluta 1e-12. Omitir la semilla cambió la derivada de la segunda muestra en más de 1.

Máximos por grupo en 48 casos frente a [PyTorch autograd FP64](../python/tests/torch_parity.py), con las ocho longitudes y tres semillas de G en las dos precisiones. Cada celda presenta el máximo absoluto y el máximo L2 relativo, que pueden proceder de casos distintos. Con referencia nula rige el umbral absoluto.

| Grupo | FP32 absoluto | FP32 relativo | FP64 absoluto | FP64 relativo |
|---|---:|---:|---:|---:|
| states | 9.389e-7 | 1.156e-7 | 0 | 0 |
| dx | 1.329e-6 | 1.326e-7 | 0 | 0 |
| dinitial | 7.325e-7 | 2.566e-7 | 0 | 0 |
| dtau | 3.763e-6 | 2.750e-6 | 4.086e-14 | 2.502e-14 |
| domega | 1.019e-4 | 2.930e-6 | 1.023e-12 | 1.721e-14 |

El oráculo complejo FP64 independiente también pasó G, incluidos ceros e impulsos a ambos lados del corte. Se verificaron trazas idénticas por bloques y gradientes dentro de tolerancia, incluidos bloques vacíos. Los resultados se limitan a estos casos.

Para reproducir, seguir la [compilación y pruebas](python.md) y ejecutar la comparación opcional desde la raíz con un entorno nuevo para PyTorch.

```sh
python -m venv .venv
.venv/bin/python -m pip install numpy==2.3.5 dist/*.whl
.venv/bin/python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -I -m unittest discover -s python/tests -p torch_parity.py -v
```

La CI del wheel usa el oráculo complejo y las diferencias centrales. La comprobación opcional de PyTorch se ejecuta por separado para mantener ligeros los entornos limpios.
