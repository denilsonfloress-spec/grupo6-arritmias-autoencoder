# Diagnóstico inter-paciente de arritmias en 37 kB

**Un enfoque de IA verde con autoencoder convolucional, agrupamiento no supervisado y calibración clínica para dispositivos portátiles**

Grupo 6 · Aprendizaje de Máquina y Minería de Datos (CIB12) · Facultad de Ingeniería Eléctrica y Electrónica, Universidad Nacional de Ingeniería (Lima, Perú)

Autores: Denilson Anderson Flores Samamé, Juan José Velásquez Montoya

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/denilsonfloress-spec/grupo6-arritmias-autoencoder/blob/main/notebooks/Semana9-11_Autoencoder_Arritmias_v7.ipynb)

---

## Resumen

Siguiendo el principio de la **IA verde**, que trata la eficiencia como criterio de evaluación al mismo nivel que la exactitud, este trabajo examina si un clasificador de arritmias puede caber en la memoria de un monitor portátil sin perder desempeño en pacientes nuevos.

El modelo es **híbrido en dos fases**:

| Fase | Qué hace | ¿Usa etiquetas? |
|---|---|---|
| **1 · Extracción geométrica** | Autoencoder convolucional (latente de 32 valores) + 4 rasgos de ritmo R-R + k-means | No |
| **2 · Asignación semántica** | Calibración clínica: cada grupo recibe una clase AAMI (N, S, V, F) con las etiquetas de DS1; red de seguridad geométrica que envía a revisión los latidos lejanos a su centroide | Sí (solo DS1) |

![Flujo metodológico](figuras/fig1_dos_fases.png)

## Resultados principales (partición inter-paciente DS1/DS2 de MIT-BIH)

| Indicador | CNN 1D (pre-test) | Propuesta |
|---|---|---|
| Parámetros para clasificar | 195 140 | **21 328** (−89 %) |
| Tamaño TFLite INT8 | 203,0 kB | **37,3 kB** |
| MACs por latido | 1 136 256 | **713 488** (−37 %) |
| Exactitud en DS2 | 82,2 ± 3,6 % | **90,7 ± 0,9 %** |
| Sensibilidad macro | 45,5 ± 0,5 % | 49,6 ± 1,2 % |
| Precisión macro | 36,7 ± 2,7 % | 44,4 ± 1,7 % |

Las hipótesis se contrastan como **no inferioridad** por paciente (margen δ = 5 puntos; IC 95 % bootstrap de la diferencia media, n = 22) y **costo** (≥ 80 % menos parámetros y < 64 kB en INT8). La CNN que también recibe los rasgos R-R sigue siendo más sensible, y los latidos de fusión (F) no se clasifican directamente: la red de seguridad los deriva a revisión.

## Estructura del repositorio

```
notebooks/
  Semana9-11_Autoencoder_Arritmias_v7.ipynb   cuaderno principal (Colab, GPU T4)
  celda_v7_para_sesion_v6.py                  celda para añadir a una sesión v6 ya ejecutada
  anteriores/                                 versiones previas (trazabilidad)
articulo/
  Articulo_Grupal6_v7_IA_verde.docx           manuscrito
  Matriz_consistencia_G6_v7.docx              matriz de consistencia y de operacionalización
  Matriz_levantamiento_observaciones_G6_v7.docx
figuras/                                      figuras del artículo
resultados/                                   contenido de salidas_v7.zip (CSV, JSON y figuras)
```

## Cómo reproducir

1. Abre el cuaderno con el botón **Abrir en Colab**.
2. *Entorno de ejecución → Cambiar tipo de entorno → GPU T4*.
3. *Entorno de ejecución → Ejecutar todo*. En modo `final` tarda ≈ 100–140 min (incluye 3 autoencoders, validación cruzada, 3 CNN de referencia y 30 ensayos de Optuna).
4. Al final se imprime el bloque **RESUMEN v7** y se descarga `salidas_v7.zip`, con todos los registros de observación, validación cruzada, Wilcoxon, no inferioridad, red de seguridad, Optuna y detector de frontera.

Para una prueba rápida, cambia `MODO = "final"` por `MODO = "prueba"` en la sección 1.

Semilla global: 42. **DS2 no interviene en ninguna decisión de diseño.**

## Datos

MIT-BIH Arrhythmia Database (Moody y Mark, 2001), descargada automáticamente desde PhysioNet: <https://physionet.org/content/mitdb/1.0.0/>. Se usa la derivación MLII, la partición inter-paciente DS1/DS2 de de Chazal et al. (2004) y se excluyen los registros con marcapasos (102, 104, 107 y 217).

## Dependencias

Ver `requirements.txt` (wfdb, numpy, pandas, scipy, scikit-learn, tensorflow, matplotlib, psutil, optuna). En Colab solo se instalan `wfdb` y `optuna`; el resto ya viene incluido.

## Agradecimientos

Al Mg. Yury Oscar Tello Canchapoma, docente del curso, por el asesoramiento metodológico, la supervisión de la investigación y la revisión preliminar del manuscrito, y a la Dra. Consuelo Carmen Negrón Martínez, evaluadora del panel, por sus observaciones.
