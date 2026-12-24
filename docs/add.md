# Suma en CPU · P1

En esta rama, con el wheel instalado, las entradas de `eml_recurrence.add(x, y)` deben ser dos arrays NumPy ordinarios del mismo tipo nativo float32 o float64 y de la misma forma.

```python
import numpy as np
from eml_recurrence import add

x = np.array([[1, 2]], dtype=np.float32)
y = np.array([[3, 4]], dtype=np.float32)
np.testing.assert_array_equal(add(x, y), [[4, 6]])
```

Se aceptan entradas alineadas y contiguas en orden C, incluso de solo lectura o compartidas. Se leen sin copia. El resultado es un ndarray independiente, escribible, contiguo en C y de igual forma y tipo. Una dimensión vacía se conserva. Dos arrays de forma () producen un ndarray de forma (), aunque NumPy pueda devolver un escalar. La aritmética nativa admite NaN e infinitos sin replicar el sistema de avisos de NumPy.

- TypeError para escalares Python o NumPy, listas, subclases, tipos mixtos, otros tipos o parámetros adicionales como out, where y alpha.
- ValueError para formas distintas incluso si se pueden difundir, memoria desalineada o vistas sin contigüidad C.

La coincidencia con numpy.add, torch.add y torch.Tensor.add solo cubre la suma de valores en ese dominio. No se acepta Tensor, ni se implementan métodos, ufunc, promoción, broadcasting, mutación, autograd o GPU.

Desde la raíz con Python 3.12, Maturin 1.17.0 y un entorno nuevo, reproducir las [pruebas](../python/tests/test_add.py) y las [tres referencias](../scripts/check_add.py).

```bash
maturin build --release --locked -i python -o dist
python scripts/verify_wheel.py dist
python -m pip install dist/*.whl numpy==2.3.0
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu
python -I scripts/check_add.py
```

En Linux x86_64 pasaron 14 casos por referencia, incluidos vacíos, forma (), ceros con signo y no finitos. La comparación exige forma y dtype idénticos e igualdad exacta de valores, con NaN en las mismas posiciones. No mide rendimiento.
