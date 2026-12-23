# Windows · reproducibilidad de wheels

La [matriz original](https://github.com/SugarFreeDoNoSo/EMLX/actions/runs/51381893126) sobre 3af5505715fc2ef2d7cb025b952a0179364d11fe usó Windows Server 2022 10.0.20348, imagen 20261213.394.1, Rust 1.89.0 x86_64-pc-windows-msvc, Maturin 1.17.0 y SOURCE_DATE_EPOCH=1798040704. En CPython 3.10–3.14 pasaron las dos instalaciones, 30 pruebas por entorno y ambos builds. Se observó la primera diferencia en el byte 2057 del ZIP. El [job de 3.10](https://github.com/SugarFreeDoNoSo/EMLX/actions/runs/51381893126/job/158753559400) registró hashes con prefijos b2f2ef00 y f7b489b0. No guardó los wheels para inspección posterior.

La hipótesis es variación al enlazar la extensión. El [workflow](../.github/workflows/native-matrix.yml) mide primero un par adicional de control sin la opción en 3.10. Después activa la opción de enlace MSVC /Brepro en ambos builds obligatorios de Windows. Para reproducir en PowerShell en el mismo entorno y ruta:

```powershell
$env:SOURCE_DATE_EPOCH = '1798040704'
$env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS = '-C link-arg=/Brepro'
python -m pip install maturin==1.17.0 pefile==2024.8.26
maturin build --locked --release -i python -o wheels
```

Repetir desde una extracción nueva del mismo sdist en la misma ruta, con salida y target limpios. Guardar el primer directorio antes de extraer el segundo. Desde el checkout, ejecutar `python scripts/wheel_diff.py primer.whl segundo.whl` con las dos rutas reales. La salida JSON muestra SHA256, diferencias de bytes desde cero, miembros por posición, CRC, metadatos ZIP y detalles de la extensión. Revisar TimeDateStamp de COFF, exportaciones, directorios de depuración, identificador CodeView y hashes de secciones. RECORD suele cambiar si cambia el contenido de la extensión. Una diferencia de ZIP no identifica por sí sola la causa primaria.

El script lee artefactos propios sin extraer, cambiar ni volver a comprimir. El control adicional informa el resultado antiguo. Para cada destino obligatorio se exige tanto el resultado del diagnóstico como cmp de los archivos completos, incluso si solo cambia un comentario. Los 20 destinos, instalaciones y controles se conservan. Un éxito con ruta fija no garantiza reproducibilidad entre rutas, toolchains o máquinas.

Esta rama parte del PR #6 para aislar la reparación de #7 y #8. Solo tras revisión y autorización específica, incorporar el cambio a la rama de empaquetado mediante un commit que conserve la historia, verificar el diff y exigir CI en el nuevo SHA y sus dependientes antes de cualquier integración. Mantener los resultados históricos. Sin permisos de publicación.
