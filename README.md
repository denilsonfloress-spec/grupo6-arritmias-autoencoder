# Autoencoder convolucional con agrupamiento no supervisado y calibración clínica para el diagnóstico inter-paciente de arritmias en dispositivos portátiles

Código y resultados del artículo del **Grupo 6** del curso *Aprendizaje de Máquina y Minería de Datos (CIB12)*, Universidad Nacional de Ingeniería (Lima, Perú).

## Resumen del método
1. **Datos:** MIT-BIH Arrhythmia Database (PhysioNet), derivación MLII, 44 registros sin marcapasos, clases AAMI N, S, V y F.
2. **Partición inter-paciente:** DS1 (22 pacientes, entrenamiento) y DS2 (22 pacientes, prueba), según de Chazal *et al.* (2004).
3. **Representación sin etiquetas:** autoencoder convolucional 1D (latente de 32 dimensiones), entrenado 3 veces con semillas distintas.
4. **Rasgos de ritmo:** 4 rasgos R-R normalizados por paciente, con una variante **causal** (media móvil exponencial) para tiempo real.
5. **Agrupamiento:** k-means sobre [latente ; w · R-R].
6. **Calibración clínica:** asignación de grupos a clases AAMI con las etiquetas de DS1 (reglas o calibrador logístico), elegida por validación cruzada de 5 particiones por registro en DS1.
7. **Controles supervisados:** CNN 1D, CNN 1D + R-R y CNN 1D + R-R balanceada.
8. **Costos:** parámetros, MACs por latido, tamaño en TensorFlow Lite (32 bits e INT8) y latencia.

## Resultados principales (DS2, 3 autoencoders × 5 semillas)

| Modelo | Exactitud (%) | Sensib. macro (%) | Precisión macro (%) | Parámetros |
|---|---|---|---|---|
| CNN 1D (pre-test) | 82,17 ± 3,64 | 45,45 ± 0,54 | 36,71 ± 2,68 | 195 140 |
| CNN 1D + R-R | 89,83 ± 1,22 | 63,64 ± 2,01 | 51,78 ± 1,50 | 195 396 |
| **Propuesta** | **90,71 ± 0,90** | 49,55 ± 1,18 | 44,40 ± 1,65 | **21 328** |

El codificador cuantizado a INT8 ocupa **37,3 kB** (la CNN, 203,0 kB) sin pérdida de desempeño. Los detalles completos están en `resumen_para_articulo.json` y en los archivos CSV.

## Contenido
| Archivo | Descripción |
|---|---|
| `autoencoder_arritmias_v6.ipynb` | Cuaderno completo del experimento (Google Colab) |
| `resumen_para_articulo.json` | Todas las métricas reportadas en el artículo |
| `registro_observacion_*.csv` | Registro de observación de los datos (semana 9) |
| `registro_cv_ae.csv`, `registro_cv_pca.csv` | Validación cruzada sobre DS1 |
| `tabla_calibracion_cv.csv`, `tabla_k_vs_wRR_cv.csv` | Selección de la calibración, *k* y *w* |
| `registro_wilcoxon.csv` | Pruebas de Wilcoxon por registro |
| `fig*.png` | Figuras del artículo |
| `requirements.txt` | Librerías necesarias |

## Cómo reproducir
1. Abrir `autoencoder_arritmias_v6.ipynb` en [Google Colab](https://colab.research.google.com/).
2. **Entorno de ejecución → Cambiar tipo de entorno → GPU T4**.
3. **Entorno de ejecución → Ejecutar todo** (modo `final`, unos 70–100 min). El cuaderno descarga la base desde PhysioNet.
4. Al final se imprime el bloque `RESUMEN` y se descarga `salidas_v6.zip`.

Los resultados pueden variar ligeramente entre ejecuciones por el no determinismo de la GPU; por eso se reportan la media y la desviación de 15 corridas.

## Datos
MIT-BIH Arrhythmia Database: https://physionet.org/content/mitdb/1.0.0/
Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine, 20*(3), 45–50.

## Licencia
Código bajo licencia MIT (ver `LICENSE`). Los datos de MIT-BIH conservan su propia licencia (Open Data Commons Attribution).
