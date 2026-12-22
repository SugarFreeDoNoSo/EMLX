# Próximos cambios independientes
1. Completado en dev2 · contrato NumPy y continuidad por bloques. Véase changes/stabilize-numpy-api.
2. Diseñar backward para entradas, estado y parámetros. Exigir gradcheck en FP64 frente a diferencias centrales.
3. Comparar Rust y PyTorch solo tras validar la misma recurrencia, precisión, entradas, gradientes y salidas. Separar costes de conversión.
4. Entrenamiento reproducible con pérdida, semillas y datos de validación.
5. GPU tras comprobar paridad de forward y backward con CPU y medir transferencias.
