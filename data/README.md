# Datos

Los microdatos no se versionan en este repositorio: son públicos, descargables y pesan ~150 MB entre los dos.

## Descarga

Fuente oficial — DANE, Estadísticas Vitales (EEVV), catálogo 878:

<https://microdatos.dane.gov.co/index.php/catalog/878>

Archivos necesarios:

| Archivo | Registros | Columnas |
|---|---|---|
| `BD-EEVV-Nacimientos-2023.csv` | 515.549 | 39 |
| `BD-EEVV-Nacimientos-2024.csv` | 453.901 | 40 |

La diferencia de una columna es `CODPAISNACMAD`, que solo existe en 2024.

## Dónde colocarlos

El notebook resuelve la ruta automáticamente. Busca en este orden:

1. `/content/drive/MyDrive/Proyecto_prediccion_bajopeso_neonato/` (Colab + Drive)
2. `/content/drive/MyDrive/`
3. `/content/` (subida directa a Colab)
4. `.` (ejecución local, junto al notebook)
5. `~/Proyecto_prediccion_bajopeso_neonato/`

**En Colab, se recomienda Drive.** Subir 150 MB por el panel de archivos es lento y se interrumpe con facilidad: una carga truncada dejó 201.695 registros en lugar de 515.549 en una versión anterior de este trabajo, y el error pasó inadvertido hasta que se contrastaron los conteos contra el archivo original. La celda de carga verifica ahora que cada archivo supere los 400.000 registros y avisa si no es así.

## Codificación

Los CSV usan **`latin-1`** (estándar del DANE) y separador `,`. Todas las columnas se leen como texto (`dtype=str`) para evitar que pandas infiera tipos y rompa los filtros: los códigos de departamento vienen con ceros a la izquierda (`'05'`, `'15'`) y los niveles educativos también (`'01'`…`'13'`).

## Diccionario de variables

El diccionario oficial está en:

<https://microdatos.dane.gov.co/index.php/catalog/878/data-dictionary/F46?file_name=BD-EEVV-Nacimientos-2024>

Conviene consultarlo: varias variables no se codifican como cabría suponer. Ver la sección "Correcciones al diccionario DANE" del README principal.
