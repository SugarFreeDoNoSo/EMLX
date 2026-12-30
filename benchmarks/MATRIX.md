# Matriz propuesta de validación y medición

**Estado — [G validado en dev3](../docs/backward.md). [C medido con enmienda](native/README.md). T y D pendientes.** C conserva llamadas individuales pareadas y añade grupos con divisores independientes por lado según el [diseño](../openspec/changes/measure-cpu-rotation/design.md). La regla original de grupos iguales sigue abajo para revisión. El [registro de hitos](../ROADMAP.md) separa la evidencia por etapa.

## Contrato común

En la [API dev2](../docs/python.md), cada muestra real entra solo en la primera coordenada. Con vectores columna y rotación antihoraria,

```text
r = exp(-1/tau)           A = r R(omega)
h[t] = A h[t-1] + (x[t], 0)
H = (h[1], ..., h[N])
```

La traza incluye ambos componentes y excluye h[0]. Un canal usa x de forma (N,), h[0] de forma (2,) y H de forma (N,2). Para el contrato futuro por lotes, proponer x de forma (B,N,C), estado (B,C,2), traza y cotangente (B,N,C,2) y parámetros (C,) compartidos entre lotes. Documentar strides y usar memoria contigua en las comparaciones principales.

La referencia de rendimiento es PyTorch en el mismo dispositivo, con idéntico orden temporal y dos componentes simultáneos. Igualar coeficientes calculados en FP64 y redondeados una vez, dtype del estado, operaciones, materialización de H y orden de reducción FP64 de parámetros. Comparar reverse manual con reverse manual. Reservar autograd de PyTorch como comprobación independiente o línea separada. Declarar fusiones, FMA y opciones de compilación. Si se introduce un scan paralelo, exigir el mismo algoritmo y partición en ambos lados para compararlo.

## Casos y condiciones de cierre

| Protocolo | Hito y referencia | Tamaños y precisión | Entregable mínimo |
|---|---|---|---|
| G | M3 · Rust frente a fórmula FP64, diferencias centrales y autograd independiente | B=C=1. N en 0, 1, 5, 255, 256, 257, 513, 2049. FP64 y regresión FP32. | Pasar cada grupo de gradientes y los controles de frontera descritos abajo. |
| C | M7 · Rust CPU release frente a PyTorch CPU eager | Un hilo, B=C=1, N en 1, 255, 256, 257, 2049, 32000. FP32 y FP64. | 12 combinaciones por semilla. Paridad, latencia, throughput, memoria y muestras por fase. |
| T | M10 · paso CPU frente al mismo SGD de PyTorch | B=C=1, N=257 y 2049. FP64 primero, después FP32. | 4 combinaciones por semilla con trayectoria de pérdida y parámetros, además del tiempo por paso. |
| D | M5 · un backend GPU frente a PyTorch en la misma GPU y G en CPU | B=1, C=1 y 128, N=1, 257 y 32000. FP32 obligatoria. FP64 si está disponible. | 6 combinaciones FP32 por semilla. Añadir T en un canal FP32. Separar transferencias y memoria del dispositivo. |

Tras M11, repetir C con C=128 y los tamaños de D antes de comparar dispositivos. N=1 con traza mide una llamada unitaria. Para decodificación medir aparte 256 llamadas consecutivas con estado residente y salida del último estado, e informar latencia por llamada. Si falta esa interfaz, señalar la medición como pendiente. No extrapolar desde una división del tiempo de la traza.

## G · exactitud y continuidad

Para backward, suministrar H, h[0], parámetros y una cotangente por fila. Exigir como salidas dx, dh[0], dτ y dω. Registrar cualquier recomputación. Usar ceros, impulso antes y después del corte, y datos aleatorios. En N=0 el objetivo vacío sin término terminal tiene gradientes cero. Para bloques vacíos intermedios, el estado y su cotangente atraviesan el bloque sin cambios.

1. En FP64 comparar con diferencias centrales del objetivo escalar, perturbando cada elemento para N ≤ 5 y, en series mayores, h[0], ambos parámetros y al menos los índices válidos primero, último y adyacentes al corte. Usar paso `1e-6 * max(1, abs(p))` sin cruzar τ=0. Aceptar por elemento `abs(error) ≤ 1e-7 + 1e-5 * abs(referencia)`.
2. Para series completas, comparar estados y cada grupo de gradientes por separado con la referencia FP64. Registrar máximo absoluto y L2 relativo. Exigir `norm(error) ≤ atol + rtol * norm(ref)`, con norma L2, (atol, rtol) de (1e-10, 1e-9) en FP64 y (1e-5, 2e-4) en FP32 para los casos amortiguados de esta matriz. Si la referencia es cero, usar solo el término absoluto. Rechazar valores no finitos en datos finitos de prueba.
3. Comparar una ejecución completa con bloques de 256 y cola parcial. Probar cortes válidos en 1, 2, 255, 256 y 257 y un bloque vacío. La traza CPU secuencial debe coincidir exactamente al conservar dtype y orden. Admitir el criterio L2 anterior para sumas de gradientes reagrupadas. Verificar que se suman las contribuciones de ambos tramos a los parámetros compartidos.
4. Conservar por separado el [control largo](../python/tests/test_rotation.py) de 32768 pasos, τ=4096 y ω en {2π/16, 0.0005, 0}. Para estado inicial (1,0) y entrada nula, exigir máximo error absoluto real frente a exp(−n/4096) cos(nω) menor que 1e-4 en FP32 y 1e-11 en FP64. No generalizar esos límites a cualquier dinámica.

### Oráculo de cinco pasos

Datos fijos, sin muestreo. Usar r=0.87, θ=0.43, h[0]=(0.23,−0.31), corte después de h[2] y pérdida L = ½ Σ ||h[t]−y[t]||² para t=1…5.

```text
u = [(0.3,-0.7), (0.6,0.4), (-0.2,0.9), (0.1,-0.25), (1.1,0.15)]
y = [(0.1,0.2), (-1,0.4), (0.2,0.8), (0.2,-0.1), (0.9,0.4)]
```

La cotangente de la cola es `g = Σ (Aᵀ)^(t−2) (h[t]−y[t])` para t=3…5. Propagar g como semilla terminal del primer tramo, añadiendo el residual de t=2 una sola vez. El control negativo mantiene el mismo forward y corta solo esa derivada con detach.

| Variante | Inyección | L esperada | g esperada en h[2] |
|---|---|---:|---|
| Referencia vectorial independiente | u completa | 5.136814559040192 | (2.053375750734361, 0.8250800506591164) |
| Adaptación al contrato de EMLX | x=(0.3, 0.6, −0.2, 0.1, 1.1), segunda componente cero | 3.034943934320234 | (1.002256262395655, −0.372762610986249) |

En la referencia vectorial suministrada, omitir g cambia el gradiente hasta 2.0727344487532484. Propagarla deja una diferencia aproximada de 4.44e-16. Esos errores pertenecen a la referencia vectorial. Para EMLX fijar τ=−1/log(0.87), ω=θ y recalcular con la inyección escalar. Si se deriva en r, aplicar dr/dτ=r/τ². Los valores de la tabla se obtienen por expansión de la recurrencia, sin ejecutar un backward nativo.

Para la variante escalar FP64 exigir errores absolutos ≤ 1e-12 en L, g y gradientes unidos frente al recorrido completo. Con detach, la pérdida debe seguir igual y la diferencia de dx[2] (índice temporal desde 1) debe ser g real, dentro de 1e-12, y superar 1 en valor absoluto. Si el control negativo pasa inadvertido, la prueba es inválida.

## T · integración de entrenamiento

Usar secuencias sintéticas independientes para ajuste y validación. Generar objetivos con la misma entrada y estado inicial, τ=6 y ω=0.2. Empezar en τ=4 y ω=0.43. Minimizar ½ suma de residuos cuadrados dividida por N, actualizando solo τ y ω con SGD sin momentum, tasa 0.01, 100 pasos de lote fijo. Reiniciar desde los mismos pesos en cada réplica.

Comparar el primer paso con G. Guardar pérdida de ajuste, validación y parámetros en 0, 1, 10 y 100. Exigir 100 pasos finitos y diferencias por escalar ≤ `ε * (1 + abs(ref))`, ε=1e-8 en FP64 y 1e-3 en FP32. Informar cuántas semillas reducen la pérdida de validación. Investigar cualquier divergencia antes de pasar a D. Este control comprueba integración y no establece calidad lingüística.

## Protocolo común de medición

- **Datos.** Usar NumPy PCG64 con semillas 2026, 2027 y 2028. Generar en FP64 normal estándar primero x y luego la cotangente de H, convertir una vez al dtype de la celda. Usar semilla +10000 para validación. Salvo fixtures y T, fijar h[0]=(0.23,−0.31), τ=−1/log(0.87) y ω=0.43 en cada canal. Compartir bytes y hashes entre backends.
- **Entorno.** Registrar SHA, comandos, flags, compilador, lockfile, versiones de Python, NumPy, PyTorch, SO, CPU, RAM y afinidad. Fijar Rust, BLAS, OpenMP y PyTorch intra/inter-op a un hilo y comprobar el valor efectivo. Otros recuentos van en series separadas. En D añadir modelo, memoria, driver, runtime, dispositivo, stream y política de energía. Desactivar precisión reducida automática y TF32 en el control.
- **Fases.** Registrar por separado compilación e inicio frío, conversión o copia de entrada y salida, forward, backward con traza preparada, actualización y paso completo de T. Medir también la llamada pública de extremo a extremo. En D aislar host→GPU y GPU→host, sincronizar antes y después de cada intervalo y reportar tiempo del dispositivo y de pared. Nunca deducir el total sumando medianas.
- **Muestras.** Comprobar paridad antes de cronometrar. Hacer 10 calentamientos por lado y 30 pares medidos por celda, fase y semilla, 15 AB y 15 BA en orden aleatorio reproducible. Para llamadas breves agrupar tantas como hagan falta para alcanzar 10 ms en el lado más rápido en una calibración separada. Fijar el mismo número en ambos lados y publicar el divisor. Restaurar entradas y estados antes de cada réplica. En T medir un paso desde un estado guardado.
- **Resumen.** Conservar observaciones crudas, sin eliminar extremos. Informar mediana y p95 por semilla en ms por llamada, p95 por rango superior (posición 29 de 30), mediana de razones pareadas PyTorch/EMLX y throughput B×N×C por segundo. Indicar si la latencia es media de un grupo. En T añadir pasos/s. Si la mayor mediana entre semillas supera 1.2 veces la menor, marcar inestable y repetir en una sesión independiente antes de comparar.
- **Memoria.** En una ejecución separada por backend, fase y semilla, medir tres procesos nuevos en Linux. Registrar RSS base tras imports, pico absoluto y diferencia en MiB. Contabilizar número de asignaciones, bytes solicitados, memoria viva máxima y ámbito del perfilador. En GPU reiniciar contadores tras calentar y separar pico asignado de reservado y RSS del host. Reportar memoria de entradas, salida y espacio auxiliar. No equiparar memoria reservada con asignaciones. Si falta instrumentación, dejar la cobertura pendiente.
- **Coste.** Indicar moneda, tarifa por hora, fuente, fecha y segundos facturados, incluidos preparación y calentamiento. Informar total y coste por millón de actualizaciones de canal medidas. Para hardware propio sin tarifa documentada indicar «no disponible» y segundos de recurso. No asumir coste cero.

## Registro y decisión

Entregar manifiesto de entorno, instrucciones y JSONL por muestra con ID de caso, backend, fase, semilla, orden, índice, forma, dtype, dispositivo, hilos, divisor, tiempo en ns, errores, memoria, coste y estado. Adjuntar motivos de omisión y enlazar mediciones separadas por ID. Para cerrar una etapa exigir todas sus celdas obligatorias, las tres semillas en casos aleatorios y cero fallos de paridad. Registrar OOM o falta de soporte como pendientes. Un resultado más lento sigue siendo evidencia válida. Las tolerancias son propuestas que deben fijarse antes de cada campaña.
