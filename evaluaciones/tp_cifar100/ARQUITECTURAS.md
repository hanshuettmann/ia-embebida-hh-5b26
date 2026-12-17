# Arquitecturas del TP de CIFAR-100

## Comparación de los cuatro modelos

Los modelos reciben una imagen RGB de `32 × 32` normalizada por canal con la media y el desvío de [datos.py](datos.py). En las tablas, los tensores siguen el orden `[lote, canales, alto, ancho]`. Cada modelo toma una imagen `[1, 3, 32, 32]` y devuelve en una pasada `[1, 100]`, con un logit por clase. La predicción es la clase con el mayor logit. El promedio global que precede a la capa lineal calcula un valor por mapa de características.

| Modelo | Bloques | Parámetros en ONNX | MACs por imagen | Pico de activaciones int8 | Tamaño del .espdl | Top-1 float en test | Top-1 int8 en test |
|---|---:|---:|---:|---:|---:|---:|---:|
| ResNet-56 de cátedra | 27 | 859.492 | 125.753.600 | 48 KB | 949,00 KB | 72,06 % | 71,83 % |
| Bronce | 9 | 96.424 | 13.041.120 | 24 KB | 136,20 KB | 63,73 % | 63,45 % |
| Plata | 9 | 81.152 | 7.570.912 | 24 KB | 118,14 KB | 62,86 % | 62,27 % |
| Oro | 7 | 30.860 | 1.806.016 | 10 KB | 59,20 KB | 54,14 % | 52,57 % |

Un MAC es una multiplicación-acumulación. En el TP, el evaluador cuenta los MACs de convoluciones y multiplicaciones matriciales. El pico de activaciones estima la memoria de los tensores vivos a un byte por valor. El tamaño del `.espdl` incluye los pesos cuantizados y la información que necesita el motor de inferencia. Las métricas estructurales se verificaron sobre los ONNX. Los tamaños cuantizados y las precisiones en test provienen de las evaluaciones oficiales registradas. [Enunciado y límites](ENUNCIADO.md) · [Evaluador](evaluar.py) · [Bitácora](BITACORA_BRONCE.md)

## 1. ResNet-56 original de la cátedra

La configuración `resnet_cifar(9)` organiza **27 bloques residuales convencionales** en tres etapas de nueve bloques. El ancho aumenta de **16 a 32 y luego a 64 canales**. [Configuración](modelos.py) · [ONNX original](baseline_resnet56.onnx)

| Tramo | Operación | Forma de salida | MACs |
|---|---|---|---:|
| Convolución inicial | Conv `3 × 3`, stride 1, BatchNorm y ReLU | `[1, 16, 32, 32]` | 442.368 |
| Etapa a `32 × 32` | 9 bloques convencionales de 16 canales, todos con stride 1 | `[1, 16, 32, 32]` | 42.467.328 |
| Etapa a `16 × 16` | 9 bloques de 32 canales. El primero reduce la resolución con stride 2 | `[1, 32, 16, 16]` | 41.418.752 |
| Etapa a `8 × 8` | 9 bloques de 64 canales. El primero vuelve a reducir con stride 2 | `[1, 64, 8, 8]` | 41.418.752 |
| Clasificador | Promedio global, aplanado y capa lineal de 64 a 100 | `[1, 100]` | 6.400 |

### Bloque convencional y conexiones residuales

El bloque `Basic` aplica `Conv 3 × 3 → BatchNorm → ReLU → Conv 3 × 3 → BatchNorm` en la rama principal. Suma el resultado con el atajo y aplica ReLU. La rama principal aprende una corrección sobre las características que llegan por el atajo. La suma ofrece al gradiente un camino directo durante el entrenamiento.

En **25 bloques**, el atajo es la identidad. En los otros dos, al comienzo de las etapas de 32 y 64 canales, el atajo usa una convolución `1 × 1` con stride 2 y BatchNorm. En esos bloques, la primera `3 × 3` de la rama principal también usa stride 2. Así ambas ramas producen tensores con la misma resolución y cantidad de canales para la suma elemento a elemento.

### Profundidad y costo

La convención de profundidad cuenta una convolución inicial, dos por bloque en la rama principal y una capa lineal, por lo que da **`1 + 27 × 2 + 1 = 56`**. Contando además las dos proyecciones `1 × 1` de los atajos, el ONNX tiene **57 convoluciones** y **27 sumas residuales**.

En una convolución densa, el cómputo por imagen depende del área de salida, los canales de entrada y salida, y el área del filtro. Entre etapas se reduce a un cuarto el área de salida y se duplica el ancho. En las convoluciones de ancho constante de cada etapa, se cuadruplica el producto de canales de entrada y salida. Eso explica por qué las tres etapas tienen costos similares. La última reúne cerca del **75 %** de los parámetros porque usa los filtros con más canales.

El pico de RAM se da en la segunda convolución del primer bloque residual. En ese punto el evaluador cuenta la entrada reservada para el atajo y las salidas de las dos convoluciones. Cada tensor tiene `16 × 32 × 32` valores y ocupa 16 KB en int8. Los tres suman **48 KB**.

## 2. Bronce — siete bloques convencionales y dos invertidos

`bronce_separable_56` reduce la profundidad a **nueve bloques** y usa **8, 20 y 56 canales** a las mismas resoluciones de la ResNet-56. El 56 del nombre corresponde a los canales de la última etapa. [Configuración](modelos.py) · [ONNX de Bronce](entregas/bronce.onnx)

| Tramo | Operación | Forma de salida | MACs |
|---|---|---|---:|
| Convolución inicial | Conv `3 × 3` de 3 a 8 canales, stride 1, BatchNorm y ReLU | `[1, 8, 32, 32]` | 221.184 |
| Etapa a `32 × 32` | 3 bloques convencionales de 8 canales, con atajo identidad | `[1, 8, 32, 32]` | 3.538.944 |
| Etapa a `16 × 16` | 3 bloques convencionales de 20 canales. El primero reduce resolución con stride 2 y proyecta el atajo | `[1, 20, 16, 16]` | 5.017.600 |
| Transición a `8 × 8` | 1 bloque convencional de 20 a 56 canales, con stride 2 y proyección en el atajo | `[1, 56, 8, 8]` | 2.523.136 |
| Bloques finales | 2 bloques residuales invertidos con expansión de 56 a 112 canales | `[1, 56, 8, 8]` | 1.734.656 |
| Clasificador | Promedio global, aplanado y capa lineal de 56 a 100 | `[1, 100]` | 5.600 |

### Bloque residual invertido con expansión

Cada uno de los dos bloques finales mantiene la resolución `8 × 8`.

1. Una convolución `1 × 1` mezcla los 56 canales de entrada y produce 112. Le siguen BatchNorm y ReLU.
2. Una convolución *depthwise* `3 × 3` filtra cada uno de los 112 canales por separado. Usa 112 grupos y conserva el ancho. Le siguen BatchNorm y ReLU.
3. Una convolución `1 × 1` vuelve a mezclar los canales y proyecta de 112 a 56. BatchNorm deja lista la salida de esa rama para sumarla con la entrada original. El bloque devuelve la suma directamente.

El bloque se llama invertido porque su representación más ancha está en el interior. Separar el filtrado espacial de la mezcla de canales cuesta **867.328 MACs** por bloque. A la misma resolución, un bloque de dos `3 × 3` densas de 56 canales cuesta **3.612.672 MACs**.

### Memoria y pesos del candidato final

El pico baja a **24 KB** porque los tres tensores vivos del primer bloque residual ahora tienen `8 × 32 × 32` valores, es decir, 8 KB cada uno. El tramo de mayor costo es la etapa de `16 × 16`, con 5,02 M de MACs.

Los pesos finales salen del promedio de las épocas 55 y 60 del entrenamiento desde cero con etiquetas. Se recalibró BatchNorm antes de exportar. El promedio produjo un único conjunto de pesos, con **65,51 % int8 en validación** y **63,45 % int8 en test**, 0,45 puntos porcentuales sobre el mínimo de Bronce. [Bitácora de Bronce](BITACORA_BRONCE.md#16-diagnóstico-de-generalización-y-promedio-de-checkpoints)

## 3. Plata — convoluciones separables en los mapas grandes

`plata_separable_56` conserva **los nueve bloques, las tres resoluciones y los anchos de Bronce**. Reemplaza los dos últimos bloques convencionales de `32 × 32` y los dos últimos de `16 × 16` por bloques separables residuales con expansión 1. Quedan **tres bloques convencionales y seis invertidos**, contando los dos del final con expansión 2. [Configuración](modelos.py) · [ONNX de Plata](entregas/plata.onnx)

| Tramo | Operación | Forma de salida | MACs |
|---|---|---|---:|
| Convolución inicial | Conv `3 × 3` de 3 a 8 canales, stride 1, BatchNorm y ReLU | `[1, 8, 32, 32]` | 221.184 |
| Etapa a `32 × 32` | 1 bloque convencional y 2 separables residuales de 8 canales | `[1, 8, 32, 32]` | 1.458.176 |
| Etapa a `16 × 16` | 1 bloque convencional con stride 2 y proyección en el atajo, seguido por 2 separables residuales de 20 canales | `[1, 20, 16, 16]` | 1.628.160 |
| Transición a `8 × 8` | 1 bloque convencional de 20 a 56 canales, con stride 2 y proyección en el atajo | `[1, 56, 8, 8]` | 2.523.136 |
| Bloques finales | 2 bloques invertidos con expansión de 56 a 112 y proyección a 56 | `[1, 56, 8, 8]` | 1.734.656 |
| Clasificador | Promedio global, aplanado y capa lineal de 56 a 100 | `[1, 100]` | 5.600 |

### Qué significa expansión 1

En esos cuatro bloques la rama principal empieza con una `3 × 3` *depthwise* que aplica un filtro a cada canal, seguida de BatchNorm y ReLU. La `1 × 1` posterior mezcla los canales, conserva el ancho y aplica BatchNorm. La salida se suma directamente con la entrada. Los bloques de `32 × 32` usan 8 grupos y los de `16 × 16` usan 20. La rama tiene dos convoluciones porque la configuración de expansión 1 omite la `1 × 1` inicial de expansión.

### Dónde aparece el ahorro

A `16 × 16`, un bloque convencional con dos convoluciones `3 × 3` de 20 canales cuesta **1.843.200 MACs**. Su reemplazo separable cuesta **148.480 MACs**: `16 × 16 × (9 × 20 + 20 × 20)`. A `32 × 32`, el reemplazo baja de **1.179.648** a **139.264 MACs** por bloque. Los cuatro cambios explican la caída de **13,04 M a 7,57 M de MACs**, cerca del **42 %**. El primer bloque convencional a `32 × 32` sigue determinando el pico de **24 KB** con sus tres tensores de 8 KB. El mayor costo individual queda en la transición convencional a `8 × 8`, con 2,52 M de MACs.

El ONNX de entrega corresponde a la **cuarta época de una continuación con etiquetas** que partió del checkpoint de la época 60. El candidato obtuvo **62,57 % int8 en validación** y **62,27 % int8 en test**. Cumplió los límites de 128 KB de pesos, 24 KB de pico y 8 M de MACs. La precisión quedó 0,27 puntos porcentuales sobre el mínimo. [Bitácora de Plata](BITACORA_BRONCE.md#evaluación-oficial-de-plata)

## 4. Oro — reducción espacial desde la primera convolución

El ONNX de Oro parte de la variante `oro_8x8` y aplica poda estructurada en dos bloques. Tiene **siete bloques** después de la convolución inicial: **un bloque convencional, dos separables sin atajo y cuatro invertidos**. Reduce de `32 × 32` a `16 × 16` en la primera convolución y a `8 × 8` en el único bloque convencional. El resto de la red opera a `8 × 8` hasta el promedio global. [Configuración base](modelos.py) · [Experimento de poda](experimento_oro.py) · [ONNX de Oro](entregas/oro.onnx)

| Tramo | Operación | Forma de salida | MACs |
|---|---|---|---:|
| Convolución inicial | Conv `3 × 3` de 3 a 16 canales, stride 2, BatchNorm y ReLU | `[1, 16, 16, 16]` | 110.592 |
| Bloque separable inicial | `3 × 3` por canal, seguida de mezcla `1 × 1` de 16 a 24 canales | `[1, 24, 16, 16]` | 135.168 |
| Bloque convencional de transición | `3 × 3` de 24 a 16 con stride 2, luego `3 × 3` de 16 a 32. Atajo `1 × 1` de 24 a 32 con stride 2 | `[1, 32, 8, 8]` | 565.248 |
| Bloques invertidos intermedios | 2 bloques con expansión de 32 a 56, filtrado *depthwise* y proyección a 32 | `[1, 32, 8, 8]` | 523.264 |
| Bloque separable de transición | `3 × 3` por canal, seguida de mezcla `1 × 1` de 32 a 48 canales | `[1, 48, 8, 8]` | 116.736 |
| Bloques invertidos finales | 2 bloques con expansión 1, filtrado *depthwise* y mezcla `1 × 1` de 48 a 48 | `[1, 48, 8, 8]` | 350.208 |
| Clasificador | Promedio global, aplanado y capa lineal de 48 a 100 | `[1, 100]` | 4.800 |

### Cómo se combinan los bloques

- **Bloques separables `DWS`.** En los dos cambios de ancho, primero se filtra cada canal por separado y luego una `1 × 1` mezcla canales para producir 24 o 48 mapas. Cada convolución va seguida de BatchNorm y ReLU. El tensor resultante pasa directamente a la etapa siguiente.
- **Bloque convencional con 16 canales internos.** La primera `3 × 3` reduce la resolución y produce 16 mapas. La segunda aumenta el ancho a 32. En paralelo, el atajo produce 32 mapas a `8 × 8`. Usar 16 canales intermedios reduce el costo de las dos convoluciones densas. Después de la suma se aplica ReLU como en los demás bloques convencionales.
- **Bloques invertidos de 32 canales.** Cada uno hace `32 → 56 → 32`, con filtrado espacial sobre los 56 canales internos. La arquitectura inicial expandía a 64. La poda retuvo los 56 canales con mayor norma L1 de los pesos de entrada a la proyección y retiró los correspondientes en la expansión, la *depthwise* y sus BatchNorm. Las entradas y salidas de 32 canales permiten el atajo identidad. Los dos recortes ahorraron **74.752 MACs**.
- **Bloques invertidos de 48 canales.** Cada uno aplica una `3 × 3` *depthwise* de 48 grupos, BatchNorm y ReLU, luego una `1 × 1` de 48 a 48 y BatchNorm. La suma con la entrada cierra el bloque.

### Dónde baja la memoria y cómo se eligió el modelo

La primera convolución ya trabaja con una salida de `16 × 16`, y la mayor parte de la red opera a `8 × 8`. El pico de RAM ocurre en la mezcla `1 × 1` del primer bloque separable, cuando conviven su entrada de `16 × 16 × 16` valores y su salida de `24 × 16 × 16`. En int8 ocupan 4 KB y 6 KB, que suman **10 KB**. El cómputo se redujo cerca de **76 % respecto de Plata**.

Se ajustaron los pesos después de podar. El candidato elegido fue el de la **época 10 de la continuación con etiquetas**, con **53,57 % int8 en validación**. La evaluación oficial obtuvo **52,57 % int8 en test**, 0,57 puntos porcentuales sobre el mínimo. El tamaño de **59,20 KB**, los **1.806.016 MACs** y el pico de **10 KB** quedaron por debajo de los límites de 64 KB, 2 M de MACs y 16 KB respectivamente. [Bitácora de Oro](BITACORA_BRONCE.md#19-red-compacta-y-poda-para-oro)

