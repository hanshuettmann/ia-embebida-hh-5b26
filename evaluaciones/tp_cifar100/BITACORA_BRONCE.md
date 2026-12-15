# Bitácora de experimentos para Bronce, Plata y Oro

El objetivo es acreditar Bronce, Plata y Oro con clasificadores comprimidos de CIFAR-100 para ESP32-S3. Cada nivel tiene sus propios límites de precisión int8, tamaño del `.espdl`, pico de activaciones y MACs. Las pruebas usan el split fijo de `datos.py` (semilla 2026), con 45.000 imágenes para entrenar y 5.000 para validar. Se usan las 5.000 para elegir las épocas por precisión float. Para comparar candidatos cuantizados se reservan las primeras 512 de validación para calibrar y se mide int8 sobre las otras 4.488. En las comparaciones que usan ese subconjunto también se indica el resultado float sobre las mismas imágenes. El test se reserva para la evaluación oficial de los candidatos ya fijados. [Enunciado y límites por nivel](ENUNCIADO.md#requisitos-y-niveles)

## Estado al 10/12/2026

El mejor resultado en validación int8 es **65,51 %**, del promedio de las épocas 55 y 60 de la separable sin profesora. Usa 136,20 KB de pesos, 13,04 M de MACs y 24 KB de activaciones. [ONNX](salidas/bronce_promedio_ep55_ep60_s0/separable_ce_promedio_55_60.onnx) · [Resultados de validación](salidas/bronce_promedio_ep55_ep60_s0/resultados.json)

El promedio de las épocas 55 y 60 de la separable sin profesora alcanzó **Bronce** en la evaluación oficial en CPU con **63,45 % int8 en test**, **136,20 KB** de pesos, **13,04 M de MACs** y **24 KB** de activaciones. El score es **0,1236**. [Evaluación oficial en CPU](salidas/bronce_promedio_ep55_ep60_s0/oficial/resultados.json) · [SHA-256 del ONNX](salidas/bronce_promedio_ep55_ep60_s0/oficial/candidato.sha256)

## Estado al 14/12/2026

La separable ajustada con etiquetas alcanzó **Plata** con **62,27 % int8 en test**, **118,14 KB** de espdl, **7,57 M de MACs** y **24 KB** de pico, según el evaluador oficial en CPU. Los dos ONNX están disponibles en la carpeta de entrega. [Modelo Bronce](entregas/bronce.onnx) · [Modelo Plata](entregas/plata.onnx) · [Resultado oficial de Plata](salidas/plata_evaluacion_final/resultados.json)

## Estado al 15/12/2026

Los tres niveles quedaron acreditados por el evaluador oficial en CPU. Bronce obtuvo **63,45 % int8**, Plata **62,27 %** y Oro **52,57 %**. El modelo de Oro usa **59,20 KB** de espdl, **1,806 M de MACs** y **10 KB** de pico. [Modelo Oro](entregas/oro.onnx) · [Resultado oficial de Oro](salidas/oro_compacto_60_s0/evaluacion_oficial.json) · [Camino a Oro](#19-red-compacta-y-poda-para-oro)

## 1. Medición del baseline y elección de arquitectura

La ResNet-56 provista usa nueve bloques por etapa y canales `(16, 32, 64)`. El evaluador rápido confirmó **125,75 M de MACs** y **48 KB** de activaciones. La accuracy float medida en validación fue **72,80 %**. El enunciado informa **949 KB** para el archivo int8 del baseline.

El pico aparece en la segunda convolución del primer bloque residual. Allí coinciden tres mapas de `32 × 32 × 16` valores vivos. Con un byte por valor en int8, suman 48 KB. Menos bloques reducen el trabajo total. Para reducir ese pico también hay que estrechar la primera etapa.

La exploración inicial exportó grafos ONNX en memoria y aplicó las comprobaciones del evaluador rápido. Se probaron anchos en ambas profundidades.

| Modelo | Anchos | MACs | Pico | Parámetros aproximados del grafo sin entrenar |
|---|---|---:|---:|---:|
| ResNet-56 | (10, 20, 40) | 49,23 M | 30 KB | 337.000 |
| ResNet-56 | (8, 12, 24) | 22,55 M | 24 KB | 127.000 |
| ResNet-56 | (8, 16, 24) | 27,08 M | 24 KB | 146.000 |
| ResNet-56 | (8, 16, 28) | 29,16 M | 24 KB | 178.000 |
| ResNet-20 | (10, 20, 40) | 16,05 M | 30 KB | 110.000 |
| ResNet-20 | (8, 20, 40) | 13,90 M | 24 KB | 107.000 |
| ResNet-20 | (8, 20, 44) | 14,92 M | 24 KB | 124.000 |
| ResNet-20 | (8, 20, 48) | 16,03 M | 24 KB | 142.000 |
| ResNet-20 | (8, 16, 32) | 10,32 M | 24 KB | 71.000 |

Se eligió la ResNet-20 para dejar margen para el tamaño del `.espdl`, que también incluye metadatos. Las mediciones de esta tabla son estructurales. El tamaño real y la accuracy se midieron después en los candidatos entrenados.

## 2. Transferencia, poda y ajuste fino

Se construyó la ResNet-20 copiando el primer bloque, el quinto y el último de cada etapa de la ResNet-56. El primero mantiene las transiciones entre etapas. Antes de recortar, se verificó que copiar todos los bloques y canales reprodujera los logits del baseline.

En cada ronda de poda, la norma L1 ordenó los filtros por la suma de los valores absolutos de sus pesos. El stem y las proyecciones de entrada definieron qué canales de salida conservar en cada etapa. Las ramas residuales y las capas que reciben esos canales se recortaron con los mismos índices. Después se ajustaron los pesos durante tres épocas con SGD y una tasa inicial de 0,01. En cada caso se guardó el mejor checkpoint según la accuracy float de validación.

| Ronda | Canales | Float tras el cambio | Mejor float | MACs | Pico |
|---|---|---:|---:|---:|---:|
| 0 · Menos bloques | (16, 32, 64) | 1,40 % | 63,46 % | 40,82 M | 48 KB |
| 1 · Poda | (14, 28, 56) | 5,58 % | 62,82 % | 31,30 M | 42 KB |
| 2 · Poda | (12, 24, 48) | 6,88 % | 59,52 % | 23,04 M | 36 KB |
| 3 · Poda | (10, 20, 40) | 6,44 % | 56,50 % | 16,05 M | 30 KB |
| 4 · Poda | (8, 20, 40) | 2,32 % | 56,86 % | 13,90 M | 24 KB |
| 20 épocas extra | (8, 20, 40) | 56,86 % | 62,50 % | 13,90 M | 24 KB |

Los dos candidatos que entraron en los límites de cómputo y activaciones se cuantizaron en CPU con la configuración oficial. Se eligió ajustar más el de 8 canales al comienzo porque tenía mayor accuracy int8, menor costo y menor pico. Las 20 épocas extra mejoraron **5,62 puntos** de accuracy int8 con la misma arquitectura. Se comprobó que el ONNX resultante reproduce los logits de PyTorch, con una diferencia absoluta máxima de alrededor de `5 × 10⁻⁶` en la entrada de verificación.

| Candidato | Tamaño real | Accuracy int8 en validación |
|---|---:|---:|
| (10, 20, 40) | 148,7 KB | 55,30 % |
| (8, 20, 40) | 144,8 KB | 55,99 % |
| (8, 20, 40), con 20 épocas extra | 146,2 KB | 61,61 % |

Antes de las épocas extra, el candidato de 8 canales dio **57,13 % float** y **55,99 % int8** sobre las mismas 4.488 imágenes. Esa brecha de 1,14 puntos permitió identificar que la mayor parte de la pérdida de precisión ya estaba presente en el modelo float.

[Registro de rondas y métricas por época](salidas/bronce_rondas/resultados.json)

Accuracy float por época en los ajustes de poda

- Ronda 0 · 53,82 % → 58,86 % → 63,46 %
- Ronda 1 · 52,02 % → 54,42 % → 62,82 %
- Ronda 2 · 47,54 % → 54,50 % → 59,52 %
- Ronda 3 · 42,58 % → 49,86 % → 56,50 %
- Ronda 4 · 42,98 % → 49,22 % → 56,86 %
- Ajuste de 20 épocas · 48,24 % → 49,16 % → 48,16 % → 51,66 % → 53,78 % → 51,86 % → 52,52 % → 53,72 % → 54,94 % → 56,26 % → 57,74 % → 58,08 % → 59,02 % → 59,90 % → 61,52 % → 61,44 % → 61,88 % → 61,90 % → 62,10 % → 62,50 %

## 3. Continuación sin profesor y diagnóstico de BatchNorm

Se retomó `ronda_4_8_20_40_extra.pth` durante 12 épocas, con una tasa inicial de **0,003**, SGD y una reducción cosenoidal de la tasa. La prueba volvió a medir el checkpoint de partida con los mismos datos. Su accuracy fue **62,50 % float** y **61,61 % int8**. La mejor época nueva dio **62,44 % float**. Se conservó el checkpoint de partida, que aparece como `inicio` en los resultados. El `val_float` de la continuación también muestra 62,50 % porque el criterio de guardado incluye la época cero. La lista `val_por_epoca` contiene los resultados de las épocas que se entrenaron.

Como diagnóstico adicional, se reiniciaron en memoria las medias y varianzas acumuladas de BatchNorm y se recalcularon con 8.192 imágenes de entrenamiento sin aumentos. Los pesos quedaron fijos durante esa prueba. La accuracy float bajó de **62,50 % a 60,74 %**. Se descartó esa modificación. El diagnóstico quedó registrado aquí y se hizo sobre una copia en memoria.

[Registro de la continuación sin profesor](salidas/bronce_continuacion/resultados.json)

## 4. Comparación con destilación

La ResNet-56 provista actúa como profesor y el modelo `(8, 20, 40)` como alumno. Para cada lote aumentado, el alumno aprende de la etiqueta y de la distribución de probabilidades del profesor sobre las 100 clases. La temperatura **4** suaviza esa distribución para dar peso a clases alternativas y `alpha = 0,5` reparte el peso de la pérdida entre ambas señales. El profesor se mantiene en modo evaluación durante el entrenamiento. El ONNX contiene solo al alumno.

La comparación parte del mismo checkpoint que la continuación sin profesor. Conserva la semilla **0**, las **12 épocas**, la tasa inicial **0,003**, el lote de **128**, el orden y aumento de los ejemplos, y el SGD con decaimiento cosenoidal. Cambia la señal con la que se ajusta al alumno. Se selecciona la mejor época por accuracy float y se vuelve a medir int8 sobre la misma validación. La métrica principal es la diferencia frente a **61,61 % int8**. Una accuracy int8 de al menos 63 % en validación y los tres límites de recursos habilitan la evaluación oficial en CPU del candidato fijado.

[Implementación del experimento](experimento_bronce.py) · [Ejemplo de destilación de la materia](../../ejemplos/knowledge_distillation/script02.py) · [Pistas del enunciado](ENUNCIADO.md#pistas)

### Resultado

La mejor época nueva con destilación fue la 12, con **62,14 % float**. La mejor época sin profesor dio **62,44 % float**. Con esta configuración, el profesor quedó 0,30 puntos por debajo de la corrida sin profesor y 0,36 puntos por debajo del checkpoint de partida.

Ambas corridas conservaron el candidato original de **62,50 % float**. En la corrida con profesor, `epoca_mejor = 0` identifica ese checkpoint. El **61,61 % int8** del archivo exportado corresponde a los pesos de partida. El candidato seleccionado sigue siendo la ResNet-20 de `(8, 20, 40)` con 20 épocas extra, con **146,2 KB** de `.espdl`, **13,90 M de MACs** y **24 KB** de activaciones. En ese punto, la evaluación oficial en test seguía pendiente.

[Registro de la destilación](salidas/bronce_destilacion/resultados.json) · [Checkpoint seleccionado en ONNX](salidas/bronce_rondas/ronda_4_8_20_40_extra.onnx)

| Época | Sin profesor | Con profesor |
|---|---:|---:|
| 1 | 58,30 % | 56,18 % |
| 2 | 59,72 % | 59,32 % |
| 3 | 58,84 % | 59,08 % |
| 4 | 60,38 % | 58,84 % |
| 5 | 60,40 % | 59,80 % |
| 6 | 60,62 % | 59,70 % |
| 7 | 61,54 % | 59,70 % |
| 8 | 60,76 % | 61,12 % |
| 9 | 61,66 % | 61,92 % |
| 10 | 61,94 % | 62,08 % |
| 11 | 62,42 % | 62,10 % |
| 12 | 62,44 % | 62,14 % |

## 5. Evaluación final del candidato en test

El candidato se eligió por sus métricas en validación antes de ejecutar el test. Se fijó el archivo `ronda_4_8_20_40_extra.onnx` y se registró su SHA-256. El evaluador de cátedra se ejecutó en CPU con su configuración completa sobre las **10.000 imágenes de test**. El 63 % usado como referencia en validación fue un criterio de las corridas exploratorias. El requisito de Bronce se aplica a la evaluación final en test.

| Métrica | Resultado oficial | Requisito de Bronce |
|---|---:|---:|
| Tamaño `.espdl` | 146,2 KB | ≤ 160 KB |
| Pico de activaciones | 24 KB | ≤ 32 KB |
| MACs | 13,90 M | ≤ 30 M |
| Accuracy float en test | 61,34 % | — |
| Accuracy int8 en test | 60,84 % | ≥ 63 % |

El evaluador informó **ningún nivel cumplido** y un score de **0,1323**. El candidato cumple los tres límites de recursos y quedó **2,16 puntos porcentuales** por debajo del requisito de accuracy int8. El resultado de test se empleó para documentar el desempeño final del candidato ya fijado.

[Resultado oficial en JSON](salidas/bronce_evaluacion_final/resultados.json) · [Huella SHA-256 registrada antes de la evaluación](salidas/bronce_evaluacion_final/candidato.sha256)

## 6. Comparación con 10 canales y análisis de profundidad

Se retomó la variante `(10, 20, 40)` a partir de su checkpoint de la ronda 3. Hasta ese momento había recibido 3 épocas de ajuste en esa ronda. Se le dieron 20 épocas adicionales con la misma tasa inicial de 0,01, decaimiento cosenoidal y SGD que en el ajuste adicional de la variante `(8, 20, 40)`. Cada variante partió de su propio historial de poda. La comparación evalúa los candidatos con el mismo presupuesto de ajuste adicional. El script usa validación por defecto y requiere una opción explícita para llamar al test.

| Candidato después de 20 épocas adicionales | Mejor float en validación | Int8 en validación | Tamaño `.espdl` | MACs | Pico |
|---|---:|---:|---:|---:|---:|
| (8, 20, 40) | 62,50 % | 61,61 % | 146,2 KB | 13,90 M | 24 KB |
| (10, 20, 40) | 62,26 % | 61,27 % | 149,4 KB | 16,05 M | 30 KB |

La variante de 10 canales mejoró desde **55,30 % int8**. La de 8 conservó la mayor accuracy int8 y usó menos recursos. La decisión se tomó en validación.

Accuracy float por época del ajuste de 10 canales

40,76 % → 49,78 % → 48,56 % → 52,52 % → 48,40 % → 52,76 % → 53,96 % → 54,32 % → 56,84 % → 57,74 % → 58,08 % → 58,04 % → 58,76 % → 59,84 % → 60,78 % → 61,16 % → 61,48 % → 61,98 % → 62,14 % → 62,26 %

[Registro del ajuste de 10 canales](salidas/bronce_10_canales/resultados.json)

### Qué conviene reducir del baseline

El perfil del grafo oficial muestra que las tres etapas aportan cerca de 42 M de MACs cada una. La última concentra **647.168 de los 850.864 pesos convolucionales**, aproximadamente **76 %**. Quitar canales allí tiene efecto sobre el archivo de pesos. La primera etapa, a resolución 32 × 32, sigue determinando el pico de activaciones.

Se transfirieron los pesos del baseline con poda L1 conservando los nueve bloques de cada etapa. Se exportaron y cuantizaron los grafos con la calibración oficial de validación. El propósito era medir su tamaño real antes de invertir tiempo en ajustarlos.

| Bloques por etapa | Canales | MACs | Pico | Tamaño `.espdl` |
|---|---|---:|---:|---:|
| (9, 9, 9) | (10, 12, 20) | 26,89 M | 30 KB | 213,4 KB |
| (9, 9, 9) | (8, 12, 18) | 20,04 M | 24 KB | 192,6 KB |

Las dos variantes sobrepasaron los 160 KB del archivo. Este resultado explica por qué los MACs y el número de parámetros estimados por `--rapido` alcanzan para descartar ciertas arquitecturas y por qué hace falta cuantizar para decidir si un modelo entra en flash.

También se midió el cambio relativo de activaciones de cada bloque con atajo identidad, calculado como `sum(|salida - entrada|) / sum(|entrada|)` sobre 1.024 ejemplos del entrenamiento sin aumentos. Se preservó el primer bloque de cada etapa y se eligieron los restantes de mayor cambio. Con tres bloques por etapa y anchos originales, la selección por activaciones dio **1,34 % float** antes de ajustar, frente al **1,40 %** de la selección original. Una variante intermedia con cinco bloques en la primera etapa y tres en las siguientes dio **1,76 %** antes de ajustar. Ninguna de esas variantes recibió ajuste en este diagnóstico. El salto de nueve a tres bloques alteró la predicción con ambos criterios de selección.

Se probaron además estas formas en memoria con el evaluador estructural.

| Bloques por etapa | Canales | MACs | Pico |
|---|---|---:|---:|
| (5, 3, 3) | (10, 20, 40) | 19,74 M | 30 KB |
| (5, 4, 3) | (8, 20, 40) | 18,10 M | 24 KB |
| (5, 4, 4) | (10, 18, 32) | 19,68 M | 30 KB |

[Registro de factibilidad con 56 capas](salidas/bronce_factibilidad_resnet56/resultados.json)

### Dos bloques adicionales al candidato de 8 canales

Se copiaron los pesos entrenados del candidato `(8, 20, 40)` y se insertaron dos bloques residuales al final de la primera etapa. La escala y el sesgo de la última BatchNorm de cada bloque nuevo se pusieron en cero. Así, **al inicio el atajo deja pasar la entrada sin cambios** y los bloques nuevos quedan disponibles para aprender durante un ajuste. Se verificó igualdad exacta de logits en ocho entradas de ejemplo.

La variante de `(5, 3, 3)` bloques obtuvo **16,26 M de MACs**, **24 KB** de pico y **155,5 KB** de `.espdl`. Con los bloques recién insertados, dio **62,50 % float** y **61,61 % int8** en validación. Esta corrida midió el punto de partida estructural. La utilidad de los bloques adicionales para mejorar la accuracy requiere ajustar sus pesos.

[Registro de la variante con dos bloques adicionales](salidas/bronce_factibilidad_5_3_3/resultados.json)

### Ajuste con dos bloques adicionales

Se dio a la variante de cinco bloques en la primera etapa el mismo presupuesto de **12 épocas**, tasa inicial **0,003**, SGD con decaimiento cosenoidal y semilla **0** que en la continuación original sin profesor. Los puntos de partida dan la misma accuracy float e int8. Cada arquitectura se entrenó una vez.

La mejor época nueva dio **62,26 % float**, frente al **62,44 %** del ajuste sin bloques adicionales y **62,50 %** de partida. Se conservaron los pesos iniciales de la variante ampliada dentro de su propia corrida. El **61,61 % int8** registrado corresponde a esos pesos. Entre las dos arquitecturas con ese resultado se conserva la de tres bloques por etapa, que ocupa **146,2 KB** frente a **155,5 KB**. La comparación se cerró con validación.

Accuracy float por época del ajuste con bloques adicionales

59,76 % → 59,96 % → 59,56 % → 59,94 % → 60,32 % → 60,34 % → 61,24 % → 61,20 % → 62,16 % → 61,64 % → 62,00 % → 62,26 %

[Registro del ajuste con bloques adicionales](salidas/bronce_5_3_3_ajuste/resultados.json)

## 7. Primer recorte gradual de la ResNet-56

Se midió una poda L1 limitada a la última etapa del baseline, donde se concentran cerca del 76 % de los pesos convolucionales. Se conservaron los 27 bloques residuales y se mantuvieron fijos los primeros dos anchos en 16 y 32 canales. Los tres candidatos se construyeron por separado a partir del mismo checkpoint. Se usaron `transferir` y `BLOQUES_BASE` de `experimento_bronce.py`. Las métricas estructurales se calcularon sobre ONNX en memoria con las funciones del evaluador oficial.

| Canales de la última etapa | Parámetros del grafo | MACs | Pico | Float recién podado | Float tras recalibrar BatchNorm |
|---|---:|---:|---:|---:|---:|
| 64, baseline | 859.492 | 125,75 M | 48 KB | 72,80 % | — |
| 60 | 781.848 | 120,81 M | 48 KB | 50,92 % | 58,74 % |
| 56 | 709.100 | 116,19 M | 48 KB | 29,64 % | 46,86 % |
| 48 | 578.292 | 107,88 M | 48 KB | 11,04 % | — |

Para recalibrar, se reiniciaron las medias y varianzas acumuladas de BatchNorm, se fijó su `momentum` en `None` y se procesaron las primeras 8.192 imágenes de entrenamiento sin aumentos, en lotes de 128. Las capas BatchNorm se pusieron en modo entrenamiento durante esas pasadas, sin gradientes. Después se midió la accuracy float en las 5.000 imágenes de validación. La mayoría de las operaciones de la red son idénticas y el pico sigue en la primera etapa, cuyo ancho se conservó.

El recorte de 64 a 60 canales eliminó **77.644 parámetros** y permitió recuperar **7,82 puntos porcentuales** al recalcular BatchNorm. Es el primer punto propuesto para un ajuste fino, por ser el que conserva mayor precisión entre los tres recortes. Esta medición se hizo en memoria y antes de actualizar pesos por gradiente. En esa medición inicial quedaba por determinar cuánta precisión recuperaba el ajuste fino.

### Ajuste fino de la variante de 60 canales

Se partió de `baseline_resnet56.pth`, se aplicó poda L1 a `(16, 32, 60)` y se recalibró BatchNorm con 8.192 imágenes de entrenamiento. Luego se ejecutaron cinco épocas con SGD, lote de 128, tasa inicial **0,003**, decaimiento cosenoidal y semilla **0**. Se conservó la **época 4** por su accuracy float en las 5.000 imágenes de validación.

| Momento | Float en validación | Int8 en validación | Tamaño `.espdl` |
|---|---:|---:|---:|
| Baseline | 72,80 % | — | — |
| Justo después de podar | 50,92 % | — | — |
| Después de recalibrar BatchNorm | 58,74 % | 58,09 % | 877,9 KB |
| Mejor checkpoint tras el ajuste | 71,78 % | 71,01 % | 876,6 KB |

Accuracy float por época del ajuste

69,80 % → 70,30 % → 71,30 % → 71,78 % → 71,48 %

El recorte eliminó **77.644 parámetros**. Recalibrar BatchNorm recuperó **7,82 puntos** y el ajuste fino recuperó otros **13,04 puntos** en float. El mejor checkpoint quedó **1,02 puntos** por debajo del baseline float. El modelo todavía usa **120,81 M de MACs** y **48 KB** de activaciones. Esta ronda mide cuánto se puede recuperar después de un recorte pequeño y deja un punto de partida para seguir comprimiendo. Se usó validación y se mantuvo cerrado el test.

[Resultados de la ronda](salidas/bronce_gradual_60/resultados.json) · [Mejor checkpoint de la ronda](salidas/bronce_gradual_60/continuacion.pth)

## 8. Segundo recorte de la última etapa

El punto de partida fue el mejor checkpoint de `bronce_gradual_60`. Su accuracy float era **71,78 %** sobre el conjunto de validación completo. Se conservaron los bloques y los anchos de las primeras dos etapas. Se compararon tres recortes L1 por separado y se recalibró BatchNorm con las primeras 8.192 imágenes de entrenamiento, igual que en la ronda anterior.

| Canales de la última etapa | Parámetros del grafo | MACs | Pico | Float recién podado | Float tras recalibrar BatchNorm |
|---|---:|---:|---:|---:|---:|
| 56 | 709.100 | 116,19 M | 48 KB | 47,14 % | 55,40 % |
| 52 | 641.248 | 111,88 M | 48 KB | 24,88 % | 42,00 % |
| 48 | 578.292 | 107,88 M | 48 KB | 17,96 % | 31,40 % |

Se eligieron **56 canales** por conservar la mayor accuracy tras recalibrar. A igual arquitectura, el recorte gradual llegó a **55,40 %** antes del ajuste, frente a **46,86 %** al podar de 64 a 56 directamente. La diferencia de **8,54 puntos** se midió antes de ajustar el candidato de 56 canales en ambas rutas. Los pesos de partida incluían el ajuste previo en la ruta gradual.

Se ajustó `(16, 32, 56)` durante cinco épocas con tasa inicial **0,003**, SGD, decaimiento cosenoidal, semilla **0** y lote de 128. Se guardó la época **5**.

| Momento | Float en validación | Int8 en validación | Tamaño `.espdl` |
|---|---:|---:|---:|
| Checkpoint de 60 canales | 71,78 % | 71,01 % | 876,6 KB |
| 56 canales, tras recalibrar BatchNorm | 55,40 % | 55,19 % | 803,3 KB |
| 56 canales, tras el ajuste | 70,60 % | 68,83 % | 804,7 KB |

Accuracy float por época

68,46 % → 68,68 % → 69,02 % → 70,46 % → 70,60 %

El recorte eliminó **72.748 parámetros** y redujo el archivo en **71,9 KB** respecto del checkpoint de 60 canales. El ajuste recuperó **15,20 puntos float** respecto a la medición posterior a BatchNorm. El pico de activaciones sigue en la primera etapa y se mantuvo en **48 KB**.

Para estimar el efecto de la cuantización se midieron ambos checkpoints float sobre las mismas **4.488 imágenes de validación** usadas en int8. En la ronda de 60 canales se obtuvo **72,10 % float** y **71,01 % int8**, con una caída de **1,09 puntos** al cuantizar. En la de 56 se obtuvo **70,90 % float** y **68,83 % int8**, con una caída de **2,07 puntos**. En esta comparación, **1,20 puntos** de la pérdida entre rondas ya aparecen en float y **0,98 puntos** adicionales se asocian a la mayor caída al cuantizar. El candidato de 56 conserva más precisión que el mejor candidato pequeño y todavía supera los límites de recursos de Bronce. La selección y el diagnóstico usaron validación.

[Resultados del ajuste de 56 canales](salidas/bronce_gradual_56/resultados.json) · [Checkpoint de la ronda](salidas/bronce_gradual_56/continuacion.pth)

## 9. Preselección de arquitecturas dentro del presupuesto de Bronce

La ResNet de 56 canales terminó con **68,83 % int8** en validación y **804,7 KB**. La ResNet-20 compacta de referencia obtuvo **61,61 % int8** y **146,2 KB**. Para intentar cerrar esa brecha se probaron redes con tres bloques por etapa que asignan más canales a la primera parte y reducen el ancho final. Se comprobó el peso real, los MACs y las activaciones antes de invertir tiempo en el ajuste.

Los cuatro prototipos cuantizados partieron de `salidas/bronce_gradual_56/continuacion.pth`. Se conservaron los bloques 1, 5 y 9 de cada etapa y se podaron con L1 a los anchos de la tabla. Los dos primeros conservaron los strides originales. Los dos últimos redujeron la resolución a 16 × 16 en el stem y mantuvieron esa resolución en la segunda etapa. La tercera quedó en 8 × 8 en los cuatro. Se recalibró BatchNorm con 8.192 imágenes de entrenamiento y se cuantizó con las primeras 512 imágenes de validación. Los anchos `(20, 24, 32)` también se perfilaron en memoria. Esa variante requería ampliar los 16 filtros iniciales del checkpoint y se sustituyó por `(16, 26, 32)` para comparar las variantes con la misma transferencia por poda.

| Primera reducción a 16 × 16 | Canales | Float en validación | Int8 en validación | Tamaño `.espdl` | MACs | Pico |
|---|---|---:|---:|---:|---:|---:|
| Segunda etapa | (10, 24, 36) | 4,38 % | 4,88 % | 143,0 KB | 17,35 M | 30 KB |
| Segunda etapa | (10, 26, 34) | 3,86 % | 4,17 % | 141,1 KB | 18,16 M | 30 KB |
| Stem | (16, 24, 34) | 5,36 % | 5,37 % | 148,0 KB | 15,12 M | 18 KB |
| Stem | (16, 26, 32) | 4,76 % | 5,26 % | 146,7 KB | 15,99 M | 20 KB |

La accuracy de estos prototipos se midió recién transferidos y podados, antes de actualizar los pesos por gradiente. Los tamaños son los archivos reales en ese punto. El tamaño y la accuracy int8 se medirán otra vez tras el ajuste. Se propone comenzar con `(10, 24, 36)` porque conserva las resoluciones originales y está dentro de los tres límites estructurales. Así se prueba si la redistribución de canales permite superar el **61,61 % int8** de la referencia. **65 % int8 en validación** es un objetivo de trabajo para disponer de margen frente al requisito oficial del **63 % en test**. La evaluación en test se reserva para el candidato final.

[Mediciones y configuraciones de los cuatro prototipos](salidas/bronce_preseleccion_compacta/resultados.json)

### Ajuste de la variante de canales (10, 24, 36)

Se retomó el checkpoint del prototipo, `salidas/bronce_preseleccion_compacta/redistribucion_24.pth`. Se hizo una única corrida de **20 épocas**, con SGD, lote de 128, tasa inicial **0,01**, decaimiento cosenoidal y semilla **0**. Se conservó la época **20** por accuracy float y se cuantizó ese checkpoint en CPU. La comparación usa la misma validación que las otras corridas.

| Candidato | Float en validación | Int8 en validación | Tamaño `.espdl` | MACs | Pico |
|---|---:|---:|---:|---:|---:|
| (10, 24, 36), recién podado y recalibrado | 4,38 % | 4,88 % | 143,0 KB | 17,35 M | 30 KB |
| (10, 24, 36), tras el ajuste | 59,46 % | 58,67 % | 144,3 KB | 17,35 M | 30 KB |
| (8, 20, 40), referencia | 62,50 % | 61,61 % | 146,2 KB | 13,90 M | 24 KB |

Accuracy float por época

32,22 % → 37,70 % → 43,08 % → 39,14 % → 45,74 % → 46,48 % → 46,72 % → 49,26 % → 51,50 % → 50,24 % → 54,58 % → 54,56 % → 55,66 % → 57,14 % → 58,08 % → 57,94 % → 59,30 % → 59,32 % → 59,26 % → 59,46 %

Medidos ambos checkpoints sobre las mismas **4.488 imágenes**, `(10, 24, 36)` alcanzó **59,60 % float** y **58,67 % int8**. La referencia logró **62,52 % float** y **61,61 % int8**. La variante nueva quedó **2,94 puntos** por debajo en int8. La menor precisión ya aparece en float. Se conserva la referencia de `(8, 20, 40)` como mejor candidato compacto. El resultado corresponde a este punto de partida y a este presupuesto de ajuste. La comparación usó validación.

[Resultados por época y cuantización en JSON](salidas/bronce_redistribucion_24_ajuste/resultados.json)

## 10. Perfil de la variante con convoluciones separables

La pista del enunciado propone reemplazar convoluciones convencionales por separables para reducir pesos y MACs. Se usó como control la ResNet-20 de (8, 20, 40). La variante conserva las primeras dos etapas, usa un bloque convencional para pasar de 16 × 16 a 8 × 8 con 56 canales y agrega dos bloques residuales invertidos con expansión 2. Las dos configuraciones se registraron en `modelos.py`.

| Grafo sin entrenar | Parámetros ONNX | MACs | Pico | Tamaño `.espdl` |
|---|---:|---:|---:|---:|
| `bronce_control` | 107.440 | 13,90 M | 24 KB | — |
| `bronce_separable_56` | 95.696 | 13,04 M | 24 KB | 136,27 KB |
| Mixta (8, 20, 48) | 78.840 | 12,01 M | 24 KB | — |
| Mixta (10, 24, 48) | 91.484 | 16,42 M | 30 KB | — |
| Mixta (8, 24, 64) | 94.396 | 13,60 M | 24 KB | — |

Las variantes (8, 20, 48) y (10, 24, 48) usaron un bloque convencional para reducir a 8 × 8 y dos invertidos para la etapa final. La de (8, 24, 64) usó dos bloques en la primera etapa, tres en la segunda y cuatro invertidos en la última, incluido el que reduce a 8 × 8. Se priorizó (8, 20, 56) para conservar las primeras etapas del control y modificar la última.

Se verificaron la interfaz y las operaciones permitidas con las funciones de `evaluar.py --rapido`. Para medir el tamaño de la variante, se exportó el ONNX con pesos inicializados con `torch.manual_seed(0)` y se cuantizó en CPU con las primeras 512 imágenes de validación en lotes de 32 y `PYTHONHASHSEED=0`. El archivo de 139.536 bytes deja 24.304 bytes de margen frente a Bronce. Queda por comparar la precisión tras entrenar ambas redes con la misma receta y volver a medir el archivo final.

## 11. Comparación desde cero y evaluación oficial

Se entrenaron `bronce_control` y `bronce_separable_56` durante 60 épocas en CPU, con ocho hilos, SGD, lote de 128, tasa máxima 0,1 con OneCycleLR, recorte y volteo horizontal. Ambas corridas usaron semilla 0 para la inicialización y una semilla 0 aplicada por separado para igualar el orden de los lotes y los aumentos. Se usaron las etiquetas de CIFAR-100 sin destilación.

Cada cinco épocas se guardó un checkpoint. Se cuantizaron las tres mejores épocas float de cada red, con 512 imágenes de calibración y 4.488 imágenes de validación para la comparación float e int8. Estos fueron los puntos que definieron la selección.

| Candidato | Época | Float en validación | Int8 en validación | Tamaño `.espdl` | MACs | Pico |
|---|---:|---:|---:|---:|---:|---:|
| Control | 60 | 61,12 % | 60,65 % | 146,2 KB | 13,90 M | 24 KB |
| Separable | 55 | 64,84 % | 65,02 % | 136,2 KB | 13,04 M | 24 KB |
| Separable | 60 | 65,91 % | 64,57 % | 136,9 KB | 13,04 M | 24 KB |

La variante separable ganó en int8 por 4,37 puntos respecto al control. La época 55 tuvo mayor precisión int8 que la 60, que había sido la mejor época float. Se fijó el ONNX de la época 55 y se registró su SHA-256 antes de la evaluación oficial.

En las 10.000 imágenes de test, el evaluador de cátedra en CPU devolvió **63,04 % float**, **62,61 % int8**, **136,2 KB de pesos**, **13,04 M de MACs** y **24 KB de activaciones**. El candidato cumplió los tres límites de recursos y quedó a **0,39 puntos** del 63 % int8 requerido para Bronce. El test se usó para medir el candidato ya fijado.

[Resultados de validación](salidas/bronce_desde_cero_60_s0/resultados.json) · [Evaluación oficial](salidas/bronce_desde_cero_60_s0/oficial/resultados.json) · [Huella del ONNX](salidas/bronce_desde_cero_60_s0/oficial/candidato.sha256)

Para reproducir la comparación de entrenamiento y validación desde la carpeta del TP, usar una carpeta nueva:

```powershell
uv run python comparar_bronce.py --salidas salidas/repeticion_bronce_desde_cero --epocas 60 --seed 0 --hilos 8
```

## 12. Entrenamiento de 120 épocas de la variante separable

La variante separable de 60 épocas todavía mejoraba en float entre las épocas 50 y 60 (61,20 %, 64,52 %, 65,50 % sobre las 5.000 imágenes de validación). Se prueba si una planificación más larga mejora la precisión int8 dentro del mismo presupuesto de recursos.

La nueva corrida usa la misma arquitectura, semilla 0, el split de `datos.py` y la receta SGD con OneCycleLR. Se entrena desde cero con un ciclo de 120 épocas. La referencia para la comparación es el 65,02 % int8 en validación de la corrida de 60 épocas. La selección se hará con validación y las tres métricas de recursos de Bronce.

```powershell
uv run python comparar_bronce.py --modelo bronce_separable_56 --epocas 120 --seed 0 --hilos 8 --salidas salidas/bronce_separable_120_s0
```

La corrida de 120 épocas terminó con **64,84 % int8 en validación** en la época 120, con 137,5 KB de pesos, 13,04 M de MACs y 24 KB de pico. Quedó 0,18 puntos por debajo de la referencia de 60 épocas. [Resultados](salidas/bronce_separable_120_s0/resultados.json)

## 13. Destilación desde el inicio y perfil para poda estructurada

La pista de destilación propone comparar el mismo alumno con y sin docente. Se reusa como control `bronce_separable_56` de 60 épocas con semilla 0, que obtuvo 65,02 % int8 en validación. La nueva corrida conserva el split, la inicialización, los lotes, los aumentos y OneCycleLR. Usa la ResNet-56 del TP como profesora desde la primera época, con temperatura 2 y alpha 0,5, una combinación del ejemplo de clase. Se combina la pérdida por las etiquetas con la pérdida por las probabilidades de la profesora. La selección y la comparación usan validación.

```powershell
uv run python comparar_bronce.py --modelo bronce_separable_56 --destilar --temperatura 2 --alpha 0.5 --epocas 60 --seed 0 --hilos 8 --salidas salidas/bronce_separable_kd_t2_a05_60_s0
```

También se perfilaron dos puntos de partida para la recomendación de agrandar antes de podar. La expansión interna de los dos últimos bloques aumenta de 112 a 168 o 224 canales a resolución 8 × 8. Los 56 canales por los que se comunica cada bloque con el siguiente se conservan. En una futura ronda se pueden quitar filtros internos completos, ajustar los pesos y registrar el checkpoint tras el ajuste, manteniendo las dimensiones del atajo residual.

| Expansión | Canales internos por bloque | Parámetros ONNX | MACs | Pico | Tamaño espdl |
|---|---:|---:|---:|---:|---:|
| 3 | 168 | 109304 | 13,91 M | 24,5 KB | 150,45 KB |
| 4 | 224 | 122912 | 14,78 M | 31,5 KB | 164,48 KB |

Los perfiles se midieron con pesos sin entrenar y calibración oficial en CPU. La precisión se medirá tras entrenar y ajustar cada candidato.

### Resultado de la destilación

| Candidato | Época | Float en validación | Int8 en validación | Tamaño espdl |
|---|---:|---:|---:|---:|
| Separable sin profesora | 55 | 64,84 % | 65,02 % | 136,2 KB |
| Separable con profesora | 50 | 62,25 % | 61,65 % | 136,9 KB |
| Separable con profesora | 55 | 64,84 % | 63,57 % | 136,9 KB |
| Separable con profesora | 60 | 65,75 % | 65,20 % | 135,5 KB |

Las precisiones se midieron en las mismas 4.488 imágenes de validación. La mejor época con profesora acertó ocho imágenes más que el mejor checkpoint sin profesora. Tuvo 13,04 M de MACs y 24 KB de activaciones. El efecto para esta configuración y semilla fue de 0,18 puntos en int8. La comparación se cerró en validación. [Resultados de destilación](salidas/bronce_separable_kd_t2_a05_60_s0/resultados.json)

### Perfil de dos recortes internos

Se usó la arquitectura de expansión 4 con pesos sin entrenar y semilla 0. En cada uno de los dos últimos bloques se recortaron de forma coordinada el filtro de expansión, el filtro depthwise y la entrada de la proyección correspondientes a cada canal interno eliminado. Al copiar todos los canales, los logits coincidieron con los del modelo original. Se verificaron la interfaz y las operaciones, y se midió el tamaño espdl con la calibración oficial en CPU.

| Canales internos por bloque | Reducción frente al punto anterior | Parámetros ONNX | MACs | Pico | Tamaño espdl |
|---:|---:|---:|---:|---:|---:|
| 208 | 7,14 % | 119 024 | 14,53 M | 29,5 KB | 160,45 KB |
| 192 | 7,69 % | 115 136 | 14,28 M | 27,5 KB | 156,42 KB |

Estos puntos miden la estructura. Una corrida de poda partirá de pesos entrenados, seleccionará los canales por importancia y ajustará los pesos después de cada recorte.

## 14. Poda estructurada y ajuste fino de la separable ancha

Se entrena desde cero la variante de 224 canales internos, con la misma receta de 60 épocas sin profesora y semilla 0 usada para el control separable de 112 canales. Se toma el mejor checkpoint ancho por precisión int8 en validación y se hacen dos rondas (224 → 208 → 192). Para decidir qué canales conservar se ordena la norma L1 de sus pesos en la convolución de proyección. La poda recorta de forma coordinada la expansión, la convolución depthwise y la proyección, manteniendo fijos los 56 canales de salida de cada bloque.

Después de cada recorte se ajustan los pesos durante ocho épocas con SGD, tasa inicial 0,003 y decaimiento cosenoidal. Se mide la precisión float recién podado y después del ajuste. Se exporta y cuantiza el mejor checkpoint float de cada ronda y se guarda como candidato para comparar precisión y recursos en validación. El segundo recorte parte de ese checkpoint de la primera ronda.

```powershell
uv run python poda_bronce_separable.py --epocas 60 --epocas-ft 8 --seed 0 --hilos 8 --salidas salidas/bronce_poda_separable_s0
```

### Resultados de la poda con pesos entrenados

Se seleccionó la época 60 de la red ancha por su precisión int8 en validación. Las medidas comparables float e int8 usan las mismas 4.488 imágenes.

| Candidato | Mejor época de ajuste | Float en validación | Int8 en validación | Tamaño espdl | MACs | Pico | Cumple recursos |
|---|---:|---:|---:|---:|---:|---:|---|
| Ancha, 224 canales | — | 66,00 % | 65,31 % | 164,42 KB | 14,78 M | 31,5 KB | No |
| Poda a 208 | 0 | 66,00 % | 65,31 % | 160,39 KB | 14,53 M | 29,5 KB | No |
| Poda a 192 | 8 | 65,89 % | 64,95 % | 156,36 KB | 14,28 M | 27,5 KB | Sí |
| Separable con destilación | — | 65,75 % | 65,20 % | 135,53 KB | 13,04 M | 24 KB | Sí |

En la primera ronda se retuvieron los pesos recién podados (época 0), que habían dado 66,00 % float sobre las 5.000 imágenes. La mejor época nueva dio 65,76 %. En la segunda ronda el ajuste recuperó 1,12 puntos float, de 64,68 % a 65,80 % sobre las 5.000 imágenes. El modelo final redujo 8.256 bytes frente a la red ancha y perdió 0,36 puntos int8. En la comparación de Pareto, la separable con destilación obtuvo mayor precisión int8 y usó menos recursos que el candidato de 192 canales. La comparación se cerró en validación.

[Resultados de las rondas](salidas/bronce_poda_separable_s0/resultados.json) · [Mediciones del entrenamiento ancho](salidas/bronce_poda_separable_s0/entrenamiento/resultados.json)

## 15. Preselección de una separable con más canales antes de la última etapa

El entrenamiento y poda de la variante ancha mostró que agregar canales internos en los bloques de 8 × 8 apenas mejoró la precisión antes de podar. La hipótesis nueva es que conviene usar parte de la capacidad antes, cuando todavía se representan detalles espaciales. Se probó un stem de 16 canales a 32 × 32, un primer bloque que reduce a 16 × 16 y una etapa intermedia de 24 o 28 canales. Al final, se usan 48 canales a 8 × 8 con bloques separables residuales.

| Canales en la etapa intermedia | Tamaño espdl | MACs | Pico |
|---:|---:|---:|---:|
| 24 | 131,30 KB | 12,07 M | 28 KB |
| 28 | 143,72 KB | 14,75 M | 30 KB |

También se perfiló una variante de 24 canales intermedios con un bloque separable adicional a 32 × 32 antes de reducir la resolución. Dio 98.172 parámetros ONNX, 12,48 M de MACs y 32 KB de pico. Se priorizó medir el espdl de los grafos con margen en activaciones.

Los ONNX pasaron el chequeo de interfaz y operaciones. Los tamaños se midieron en CPU con 512 imágenes de calibración y pesos sin entrenar, con semilla 0. Se preseleccionó `bronce_etapa_media_28` porque permite probar el mayor ancho intermedio de estas dos variantes dentro de los tres límites de Bronce. La comparación propuesta usa la misma receta de 60 épocas sin profesora y semilla 0 que la separable original. La referencia para medir el efecto de la arquitectura es 65,02 % int8. La mejor marca hasta esta etapa es 65,20 % int8 con destilación.

```powershell
uv run python comparar_bronce.py --modelo bronce_etapa_media_28 --epocas 60 --seed 0 --hilos 8 --salidas salidas/bronce_etapa_media_28_s0
```

### Resultado de la comparación de arquitectura

Se entrenó `bronce_etapa_media_28` durante 60 épocas sin profesora, con semilla 0 para los pesos y para los datos. Se usaron SGD y OneCycleLR con el mismo presupuesto que el control separable. Las medidas float e int8 de la tabla usan las mismas 4.488 imágenes de validación.

| Candidato | Época | Float en validación | Int8 en validación | Tamaño espdl | MACs | Pico |
|---|---:|---:|---:|---:|---:|---:|
| Etapa media de 28 canales | 50 | 60,92 % | 59,31 % | 143,72 KB | 14,75 M | 30 KB |
| Etapa media de 28 canales | 55 | 64,64 % | 63,90 % | 143,06 KB | 14,75 M | 30 KB |
| Etapa media de 28 canales | 60 | 65,69 % | 64,57 % | 143,06 KB | 14,75 M | 30 KB |
| Separable original sin profesora | 60 | 65,91 % | 64,57 % | 136,86 KB | 13,04 M | 24 KB |
| Mejor separable original sin profesora | 55 | 64,84 % | 65,02 % | 136,20 KB | 13,04 M | 24 KB |
| Mejor separable original con profesora | 60 | 65,75 % | 65,20 % | 135,53 KB | 13,04 M | 24 KB |

Los tres checkpoints de la nueva red cumplieron los límites de recursos. En la época 60, la etapa intermedia más ancha igualó la precisión int8 de la separable original en esa época. El mejor checkpoint nuevo quedó 0,45 puntos por debajo del mejor control sin profesora y 0,62 puntos por debajo de la referencia con profesora, con mayor costo en las tres métricas. Se cerró la comparación en validación. [Resultados](salidas/bronce_etapa_media_28_s0/resultados.json)

## 16. Diagnóstico de generalización y promedio de checkpoints

Con la semilla 0 se seleccionaron 8.192 imágenes de entrenamiento sin aumentos. Se midieron los mismos checkpoints sobre las otras 4.488 imágenes de validación, tras excluir las 512 de calibración.

| Checkpoint | Float en entrenamiento | Float en validación | Diferencia |
|---|---:|---:|---:|
| Separable sin profesora, época 55 | 73,01 % | 64,84 % | 8,17 puntos |
| Separable con profesora, época 60 | 75,32 % | 65,75 % | 9,56 puntos |
| Etapa intermedia de 28 canales, época 60 | 75,45 % | 65,69 % | 9,77 puntos |

Para probar una alternativa sin volver a entrenar, dentro de cada corrida separable se promediaron con peso 0,5 los tensores de las épocas 55 y 60. Se conservaron los contadores enteros de la época 60. Se recalibraron las estadísticas de BatchNorm con las 8.192 imágenes de entrenamiento seleccionadas con semilla 0, usando `augment` en lotes de 128, con semilla 0. Cada candidato exportó un solo conjunto de pesos e hizo una pasada por imagen.

| Promedio de checkpoints | Float antes de recalibrar BN | Float después de recalibrar BN | Int8 en validación | Tamaño espdl | MACs | Pico |
|---|---:|---:|---:|---:|---:|---:|
| Separable sin profesora | 65,69 % | 65,62 % | 65,51 % | 136,20 KB | 13,04 M | 24 KB |
| Separable con profesora | 65,73 % | 65,44 % | 64,71 % | 136,86 KB | 13,04 M | 24 KB |

El promedio de la corrida sin profesora mejoró 0,49 puntos respecto a su mejor checkpoint individual y 0,31 respecto a la mejor referencia previa, aproximadamente 14 imágenes adicionales de validación. La comparación se cerró en validación. [Resultados](salidas/bronce_promedio_ep55_ep60_s0/resultados.json)

### Evaluación oficial del promedio

Se fijó el ONNX promediado sin profesora por su **65,51 % int8 en validación** y se registró su SHA-256 antes de evaluar. El evaluador de la cátedra, en CPU y sobre las 10.000 imágenes de test, midió **63,73 % float** y **63,45 % int8**. El candidato cumplió Bronce con **0,45 puntos porcentuales** sobre el mínimo y un score de **0,1236**.

[Resultado oficial](salidas/bronce_promedio_ep55_ep60_s0/oficial/resultados.json) · [Huella del candidato](salidas/bronce_promedio_ep55_ep60_s0/oficial/candidato.sha256)

## 17. Cutout como cambio en la receta de entrenamiento

Se prueba si un aumento adicional reduce la brecha entre entrenamiento y validación. Se usa la separable de 56 canales con la misma inicialización, 60 épocas, semilla 0, lotes, recortes, volteos y OneCycleLR de la corrida sin profesora. En el entrenamiento se reemplaza un cuadrado de 8 × 8 de cada imagen aumentada por ceros en los tres canales normalizados. Las posiciones se eligen con un generador independiente. La arquitectura y la inferencia conservan la misma configuración.

La referencia directa para el efecto de Cutout es el 65,02 % int8 del mejor checkpoint individual sin profesora. El 65,51 % del promedio de checkpoints es la mejor marca de validación previa.

```powershell
uv run python comparar_bronce.py --modelo bronce_separable_56 --cutout 8 --epocas 60 --seed 0 --hilos 8 --salidas salidas/bronce_separable_cutout8_s0
```

### Resultado de Cutout

| Modelo, época 60 | Float en la muestra de entrenamiento | Float en validación | Int8 en validación | Tamaño espdl |
|---|---:|---:|---:|---:|
| Separable sin Cutout | 74,27 % | 65,91 % | 64,57 % | 136,86 KB |
| Separable con Cutout 8 × 8 | 72,41 % | 64,73 % | 63,30 % | 136,20 KB |

La muestra de entrenamiento contiene las mismas 8.192 imágenes sin aumentos del diagnóstico anterior. Ambas métricas de validación se midieron sobre las mismas 4.488 imágenes. Con Cutout, las precisiones bajaron 1,86 puntos float en entrenamiento, 1,18 puntos float en validación y 1,27 puntos int8 en validación. La brecha entre entrenamiento y validación se redujo de 8,36 a 7,68 puntos porque cayó más la precisión en entrenamiento.

La época 60 fue el mejor checkpoint con Cutout de los tres cuantizados (59,92 %, 62,68 % y 63,30 % int8 en las épocas 50, 55 y 60). Cumplió los tres límites de recursos con 136,20 KB, 13,04 M de MACs y 24 KB de pico. El promedio sin Cutout de las épocas 55 y 60 conserva la mejor marca en validación (65,51 % int8). [Resultados de Cutout](salidas/bronce_separable_cutout8_s0/resultados.json)

## 18. Primera ronda hacia Plata

### Perfiles iniciales para elegir por dónde reducir

El modelo de Bronce tenía 13,04 M de MACs y 24 KB de pico. La etapa de 16 × 16 era la más costosa con 5,02 M de MACs. Para llegar a Plata había que bajar a 8 M y 128 KB de espdl, conservando un pico de hasta 24 KB. Se partió del promedio de las épocas 55 y 60. Los perfiles se calcularon en memoria con las funciones del evaluador oficial. Donde hay una medición de precisión, se usaron las 4.488 imágenes de validación fuera de la calibración y los pesos se midieron inmediatamente después del cambio, antes del ajuste fino.

| Cambio respecto a Bronce | Canales | MACs | Pico | Float inmediato |
|---|---|---:|---:|---:|
| Poda de las salidas de los bloques | (8, 18, 56) | 12,05 M | 24 KB | 21,43 % |
| Poda de las salidas de los bloques | (7, 16, 52) | 9,74 M | 21 KB | 2,87 % |
| Poda de las salidas de los bloques | (6, 14, 48) | 7,68 M | 18 KB | 1,80 % |
| Poda de canales internos | (8, 18, 56) | 12,54 M | 24 KB | 60,47 % |
| Poda de canales internos | (7, 16, 56) | 11,60 M | 24 KB | 38,46 % |
| Poda de canales internos | (6, 14, 52) | 10,49 M | 24 KB | 29,66 % |
| Poda de canales internos | (5, 11, 48) | 9,12 M | 24 KB | 15,51 % |
| Poda de canales internos | (4, 8, 48) | 7,94 M | 24 KB | 4,70 % |
| Primera reducción espacial en el stem | (8, 20, 56) | 10,22 M | 17,5 KB | 34,85 % |
| Primera reducción espacial en el stem | (8, 18, 56) | 9,23 M | 17,5 KB | — |
| Primera reducción espacial en el stem | (8, 16, 56) | 8,34 M | 17,5 KB | — |
| Primera reducción espacial en el stem | (8, 16, 52) | 7,82 M | 16,25 KB | — |
| Primera reducción espacial en el stem | (8, 16, 48) | 7,33 M | 15 KB | — |
| Más bloques separables con stem a 32 × 32 | (8, 20, 56) | 7,57 M | 24 KB | — |

En la poda de salidas se recortaron de forma coordinada los filtros, las entradas de las convoluciones siguientes y los atajos. En la poda interna se retuvieron los canales con mayor norma L1 en la entrada de la segunda convolución y se aplicaron los mismos índices a la primera convolución y su BatchNorm. Cada diagnóstico de poda partió de los mismos pesos de Bronce. En la prueba de reducción temprana con los anchos originales se copiaron todos los pesos y se trasladó el stride 2 de la transición de etapa al stem.

Se eligió ajustar primero el recorte interno de 20 a 18 canales en la etapa de 16 × 16. Conservó 60,47 % float inmediatamente después de la poda, frente al 21,43 % del recorte aplicado a las salidas con la misma reducción de ancho. Los perfiles con menos de 8 M de MACs quedaron como alternativas para entrenar o ajustar.

### Primer ajuste fino desde Bronce


Se parte del promedio de las épocas 55 y 60 que alcanzó Bronce. En los tres bloques convencionales de la etapa de 16 × 16 se reducen de 20 a 18 los canales entre las dos convoluciones. Se conservan los canales de mayor norma L1 en la entrada de la segunda convolución. El mismo recorte se aplica a las salidas de la primera convolución y de su BatchNorm. Las salidas de los bloques, los atajos y las resoluciones se conservan.

Se ajustó durante ocho épocas en CPU, con semilla 0, ocho hilos, SGD, tasa inicial de 0,003 y decaimiento cosenoidal. Se eligió la época 6 por su 65,28 % float sobre las 5.000 imágenes de validación. La tabla usa las mismas 4.488 imágenes para comparar float e int8, después de reservar 512 para calibrar en CPU.

| Candidato | Float recién podado | Float en validación | Int8 en validación | Tamaño espdl | MACs | Pico |
|---|---:|---:|---:|---:|---:|---:|
| Bronce, promedio de épocas 55 y 60 | — | 65,62 % | 65,51 % | 136,20 KB | 13,04 M | 24 KB |
| Poda interna a 18 canales, época 6 | 60,47 % | 65,60 % | 64,08 % | 135,00 KB | 12,54 M | 24 KB |

La poda ahorró 497.664 MACs y 1.232 bytes. El ajuste recuperó 5,13 puntos float en las 4.488 imágenes. La brecha entre float e int8 subió de 0,11 a 1,52 puntos. El candidato sigue por encima de los límites de Plata de 8 M de MACs y 128 KB. Antes de encadenar recortes, se perfila una red con más bloques separables que conserva el stem a 32 × 32.

```powershell
uv run python poda_plata.py --salidas salidas/repeticion_plata_poda_interna --epocas-ft 8 --lr-ft 0.003 --seed 0 --hilos 8
```

[Resultados de la primera ronda](salidas/plata_poda_interna_s0/resultados.json)

### Preselección de la variante separable

La variante `plata_separable_56` mantiene una convolución inicial a 32 × 32 y sustituye los dos últimos bloques convencionales de las etapas de 32 × 32 y 16 × 16 por bloques residuales con convoluciones separables y expansión 1. Así reduce el costo de las convoluciones sin adelantar la primera reducción espacial.

Con pesos inicializados con semilla 0, el evaluador rápido midió **7,57 M de MACs** y **24 KB de activaciones**. La cuantización en CPU con 512 imágenes de calibración produjo un archivo de **117,53 KB**. El tamaño y la precisión int8 se vuelven a medir con pesos entrenados. [Perfil de la arquitectura inicial](salidas/plata_perfil_separable_s0/resultados.json)

```powershell
uv run python comparar_bronce.py --modelo plata_separable_56 --epocas 60 --seed 0 --hilos 8 --salidas salidas/plata_separable_60_s0
```

### Entrenamiento desde cero de la variante separable

Se entrenó durante 60 épocas sin destilación, con SGD, OneCycleLR, semilla 0 y ocho hilos. Se cuantizaron las tres mejores épocas por precisión float en las 5.000 imágenes de validación. También se promediaron los pesos de las épocas 55 y 60 y se recalibró BatchNorm con la receta de la sección 16, que usa 8.192 imágenes aumentadas del entrenamiento y semilla 0. Para repetir el promedio, se usa el mismo bloque de reproducción con la carpeta `salidas/plata_separable_60_s0` y el prefijo de checkpoint `plata_separable_56`.

Se fijaron 60 épocas para comparar arquitecturas con la misma receta. En Bronce, el ciclo de 120 épocas desde cero había dado 64,84 % int8 en validación frente a 65,02 % en el de 60 épocas. Para la separable de Plata se midió además una continuación corta desde la época 60, detallada más abajo.

Las mediciones float e int8 de la tabla usan las mismas 4.488 imágenes de validación.

| Candidato | Float en validación | Int8 en validación | Tamaño espdl | MACs | Pico |
|---|---:|---:|---:|---:|---:|
| Época 50 | 58,93 % | 57,64 % | 118,14 KB | 7,57 M | 24 KB |
| Época 55 | 61,83 % | 61,23 % | 118,14 KB | 7,57 M | 24 KB |
| Época 60 | 62,79 % | 61,94 % | 118,14 KB | 7,57 M | 24 KB |
| Promedio de épocas 55 y 60 | 62,86 % | 60,58 % | 118,14 KB | 7,57 M | 24 KB |

La época 60 obtuvo la mayor precisión int8 de los cuatro candidatos. Su brecha entre float e int8 fue de 0,85 puntos y todavía queda a 2,56 puntos del objetivo de trabajo de 64,5 % int8 en validación. El promedio obtuvo 0,07 puntos más en float y 1,36 puntos menos en int8 que la época 60. Los cuatro candidatos cumplen los límites de recursos de Plata. La comparación se cerró en validación.

[Resultados de 60 épocas](salidas/plata_separable_60_s0/resultados.json) · [Resultados del promedio](salidas/plata_promedio_ep55_ep60_s0/resultados.json)

### Doce épocas adicionales desde el checkpoint de la época 60

Antes del ajuste se evaluaron los checkpoints de las épocas 50, 55 y 60 en la misma muestra de 8.192 imágenes de entrenamiento sin aumentos y en las 4.488 imágenes de validación fuera de la calibración. La precisión float en entrenamiento fue 66,63 %, 71,22 % y 73,27 %. En validación fue 58,93 %, 61,83 % y 62,79 %. La brecha creció de 7,69 a 10,48 puntos.

Se retomaron los pesos de la época 60 con SGD, tasa inicial 0,003, decaimiento cosenoidal durante 12 épocas, lote de 128 y semilla 0. Se cuantizó el inicio y los checkpoints de las épocas adicionales 4, 8 y 12. Las siguientes mediciones float e int8 usan las mismas 4.488 imágenes.

| Épocas adicionales | Float en validación | Int8 en validación | Tamaño espdl |
|---:|---:|---:|---:|
| 0 | 62,79 % | 61,94 % | 118,14 KB |
| 4 | 62,59 % | 62,57 % | 118,14 KB |
| 8 | 62,59 % | 62,05 % | 118,81 KB |
| 12 | 62,77 % | 62,12 % | 118,81 KB |

La época adicional 4 ganó 0,62 puntos int8 respecto del inicio. Todos los puntos mantuvieron 7,57 M de MACs y 24 KB de pico. El mejor quedó a 1,93 puntos del objetivo de trabajo de 64,5 % int8 en validación. Esta corrida sirve como control para medir el efecto de la destilación.

```powershell
uv run python continuar_plata.py --salidas salidas/repeticion_plata_continuacion_ce --seed 0 --hilos 8
uv run python continuar_plata.py --salidas salidas/repeticion_plata_continuacion_kd --destilar --seed 0 --hilos 8
```

[Resultados del ajuste con etiquetas](salidas/plata_continuacion_ce_s0/resultados.json)

### Comparación del ajuste con y sin destilación

Se repitió la continuación desde el mismo checkpoint de la época 60. Se mantuvieron el presupuesto de 12 épocas, semilla, orden de lotes, aumentos, tasa de aprendizaje y decaimiento. En la segunda corrida, la ResNet-56 de cátedra aportó probabilidades como profesora con temperatura 2 y peso 0,5 en la pérdida. Las dos corridas cuantizaron el punto de partida y las mismas tres épocas.

| Épocas adicionales | Int8 con etiquetas | Int8 con destilación | Tamaño espdl con destilación |
|---:|---:|---:|---:|
| 0 | 61,94 % | 61,94 % | 118,14 KB |
| 4 | 62,57 % | 61,88 % | 119,48 KB |
| 8 | 62,05 % | 62,28 % | 119,47 KB |
| 12 | 62,12 % | 62,54 % | 118,14 KB |

El mejor checkpoint destilado llegó a **62,54 % int8**, una imagen correcta menos que el mejor ajuste con etiquetas sobre las mismas 4.488 imágenes. Ambos cumplen los límites de recursos de Plata. El control de la época adicional 4 conserva el mejor resultado en validación. La comparación se cerró en validación.

[Resultados de la destilación](salidas/plata_continuacion_kd_s0/resultados.json)

### Perfil de un bloque con más canales internos

Se perfiló en memoria una variante que agrega una expansión de 20 a 36 canales internos al primer bloque separable residual de la etapa de 16 × 16. Se partió del mejor checkpoint con etiquetas. La expansión copia los 20 canales y duplica 16. La convolución por canal copia los filtros correspondientes y la proyección empieza con peso cero en las 16 entradas nuevas. Se conserva la salida de 20 canales hacia el atajo.

El candidato reprodujo exactamente los logits del checkpoint original en 128 imágenes de validación. El análisis del ONNX confirmó **7,87 M de MACs** y **24 KB de pico**. El tamaño espdl y la precisión int8 se midieron en el experimento siguiente.

### Ajuste del bloque ampliado a 36 canales

Se partió del mejor punto de la continuación con etiquetas, `extra_04.pth`, y se amplió el bloque con la inicialización del perfil anterior. El modelo ampliado conservó los logits float de las 128 imágenes de comprobación y el **62,57 % int8** en validación. Luego se ajustó durante 12 épocas con etiquetas, SGD, tasa inicial 0,003, decaimiento cosenoidal y semilla 0.

| Épocas desde la ampliación | Float en validación | Int8 en validación | Tamaño espdl |
|---:|---:|---:|---:|
| 0 | 62,59 % | 62,57 % | 120,59 KB |
| 4 | 62,25 % | 61,23 % | 120,59 KB |
| 8 | 62,70 % | 61,61 % | 121,25 KB |
| 12 | 62,70 % | 61,61 % | 120,59 KB |

Los cuatro puntos cumplieron los límites de recursos de Plata con **7,87 M de MACs** y **24 KB** de pico. A las 12 épocas, la norma L2 de los pesos de proyección desde los canales agregados pasó de 0 a 0,164. La precisión float subió 0,11 puntos y la int8 cayó 0,96 puntos respecto del inicio ampliado. Este ajuste se cerró en validación. Se conserva el modelo de **118,14 KB y 7,57 M de MACs** con **62,57 % int8**.

```powershell
uv run python continuar_plata.py --origen salidas/plata_continuacion_ce_s0/extra_04.pth --ampliar --salidas salidas/repeticion_plata_ampliacion36 --seed 0 --hilos 8
```

[Resultados del ajuste con 36 canales internos](salidas/plata_ampliacion36_s0/resultados.json)

### Comparación final con reducción espacial temprana

Se probó una variante con canales (8, 16, 52) que baja a 16 × 16 en la primera convolución. Así puede conservar más bloques convencionales dentro del presupuesto de MACs. El perfil inicial dio **117,44 KB** de espdl, **7,82 M de MACs** y **16,25 KB** de pico. Se entrenó desde cero con la misma receta de 60 épocas, SGD, OneCycleLR, semilla 0 y ocho hilos que la separable. La tabla usa las 4.488 imágenes fuera de la calibración.

| Candidato | Float en validación | Int8 en validación | Tamaño espdl | MACs | Pico |
|---|---:|---:|---:|---:|---:|
| Reducción temprana, época 50 | 56,80 % | 56,51 % | 118,03 KB | 7,82 M | 16,25 KB |
| Reducción temprana, época 55 | 60,29 % | 59,58 % | 118,03 KB | 7,82 M | 16,25 KB |
| Reducción temprana, época 60 | 61,25 % | 60,18 % | 118,03 KB | 7,82 M | 16,25 KB |
| Separable, cuarta época de ajuste con etiquetas | 62,59 % | 62,57 % | 118,14 KB | 7,57 M | 24 KB |

Se eligió la separable ajustada con etiquetas por su mayor precisión int8 en validación. La variante con reducción temprana queda como punto de menor pico.

```powershell
uv run python comparar_bronce.py --modelo plata_reduccion_temprana --epocas 60 --seed 0 --hilos 8 --salidas salidas/repeticion_plata_reduccion_temprana
```

[Perfil inicial](salidas/plata_perfil_reduccion_temprana_s0/resultados.json) · [Resultados de entrenamiento y validación](salidas/plata_reduccion_temprana_60_s0/resultados.json)

### Evaluación oficial de Plata

Antes de usar el test se fijó una copia del ONNX `extra_04.onnx` de la continuación con etiquetas y se registró su SHA-256. El evaluador oficial en CPU, sobre las 10.000 imágenes de test, midió **62,86 % float** y **62,27 % int8**. Con **118,14 KB** de espdl, **7,57 M de MACs** y **24 KB** de pico, el candidato alcanzó **Plata**. Se guardó una copia idéntica del ONNX evaluado en `entregas/plata.onnx`.

```powershell
uv run python evaluar.py entregas/plata.onnx --device cpu
```

[ONNX de entrega](entregas/plata.onnx) · [Selección previa al test](salidas/plata_evaluacion_final/seleccion.json) · [SHA-256](salidas/plata_evaluacion_final/candidato.sha256) · [Resultado oficial en CPU](salidas/plata_evaluacion_final/resultados.json)

## 19. Red compacta y poda para Oro

Los tres bloques convencionales de Plata sumaban 5,03 M de MACs. Para reducir el costo se adelantó la primera reducción espacial al stem y se dejó un solo bloque convencional en la transición a 8 × 8. Las dos redes comparten los mismos canales y bloques. La última transición conserva mapas de 8 × 8 en una variante y los reduce a 4 × 4 en la otra.

### Arquitectura y preselección

| Etapa | Resolución de salida | Canales de salida | Operación |
|---|---|---:|---|
| Stem | 16 × 16 | 16 | Convolución 3 × 3 con stride 2 |
| Etapa inicial | 16 × 16 | 24 | Un bloque separable |
| Reducción a 8 × 8 | 8 × 8 | 32 | Un bloque residual convencional con stride 2 y 16 canales internos |
| Mezcla a 8 × 8 | 8 × 8 | 32 | Dos bloques residuales invertidos con 64 canales internos |
| Transición final | 8 × 8 o 4 × 4 | 48 | Un bloque separable con stride 1 en `oro_8x8` y stride 2 en `oro_4x4` |
| Etapa final | 8 × 8 o 4 × 4 | 48 | Dos bloques residuales separables con expansión 1 |

Las dos redes reciben un tensor RGB float normalizado de forma fija `[1, 3, 32, 32]`. Terminan con un promedio global y una capa lineal de 100 logits. En el perfil inicial se usaron pesos sin entrenar y se serializó el grafo cuantizado en memoria. Ambas variantes dieron 59,73 KB de espdl y 10 KB de pico. Mantener 8 × 8 elevó el cómputo de 1,531 a 1,881 M de MACs. El perfil exploratorio también incluyó una variante mixta más ancha (1,648 M y 10 KB) y una enteramente separable (1,713 M y 18 KB). La segunda excedía el pico de Oro. Se entrenó la pareja que permitía comparar el efecto de la resolución final con los mismos canales y bloques. [Configuraciones](modelos.py) · [Límites oficiales](reglas.json)

### Entrenamiento y resultados en validación

Ambas variantes se entrenaron 60 épocas desde cero con etiquetas, lote de 128, semilla 0 y ocho hilos en CPU. Se usó SGD con Nesterov, momento 0,9 y decaimiento de pesos 0,0005. OneCycleLR usó una tasa máxima de 0,1. Los aumentos de entrenamiento fueron recorte aleatorio con relleno de cuatro píxeles y volteo horizontal. Se guardaron checkpoints cada cinco épocas y se cuantizaron los tres mejores de cada variante por precisión float sobre las 5.000 imágenes de validación. [Historial de `oro_8x8`](salidas/oro_compacto_60_s0/oro_8x8/oro_8x8.log.json) · [Historial de `oro_4x4`](salidas/oro_compacto_60_s0/oro_4x4/oro_4x4.log.json)

| Candidato | Época | Float en validación | Int8 en validación | Tamaño espdl | MACs | Pico |
|---|---:|---:|---:|---:|---:|---:|
| Oro 8 × 8 | 60 | 54,28 % | 52,63 % | 60,39 KB | 1,881 M | 10,0 KB |
| Oro 8 × 8 | 55 | 53,10 % | 50,80 % | 60,39 KB | 1,881 M | 10,0 KB |
| Oro 8 × 8 | 50 | 49,18 % | 49,06 % | 61,06 KB | 1,881 M | 10,0 KB |
| Oro 4 × 4 | 60 | 52,36 % | 49,31 % | 60,39 KB | 1,531 M | 10,0 KB |
| Oro 4 × 4 | 55 | 51,78 % | 51,49 % | 60,39 KB | 1,531 M | 10,0 KB |
| Oro 4 × 4 | 50 | 49,22 % | 46,68 % | 59,72 KB | 1,531 M | 10,0 KB |
| Poda a 56 canales internos | — | 49,31 % | 47,95 % | 59,20 KB | 1,806 M | 10,0 KB |
| Poda a 56 con ajuste fino | 6 | 54,19 % | 53,36 % | 59,20 KB | 1,806 M | 10,0 KB |
| Continuación con etiquetas | 10 | 54,50 % | 53,57 % | 59,20 KB | 1,806 M | 10,0 KB |
| Continuación con destilación | 12 | 54,28 % | 52,87 % | 59,88 KB | 1,806 M | 10,0 KB |

La tabla mide float e int8 en las 4.488 imágenes de validación que quedaron después de reservar 512 para calibración. En las corridas desde cero se indica la época de entrenamiento y, en los ajustes, la época adicional seleccionada por precisión float.

### Poda y continuaciones

La variante de 8 × 8 ganó la comparación con 52,63 % int8 en la época 60. El mejor resultado de la variante de 4 × 4 fue 51,49 % en la época 55. Desde su época 60 se podaron dos bloques de 64 a 56 canales internos. La norma L1 de las entradas de la proyección definió qué canales conservar. Se aplicó el mismo recorte a la expansión, a la convolución por canal y a sus BatchNorm, sin cambiar las salidas hacia los atajos. El ajuste fino de ocho épocas con SGD y tasa inicial 0,003 aumentó la precisión int8 del modelo podado de 47,95 % a 53,36 %. El candidato ajustado ahorró 74.752 MACs y 1.216 bytes respecto del punto de partida, y quedó dentro del presupuesto de Oro en la primera ronda. Se había previsto bajar a 48 canales internos si la ronda a 56 seguía fuera del presupuesto. La ronda a 56 cumplió los tres límites de recursos y cerró la poda.

La meta de trabajo era 54,5 % int8 en validación, 2,5 puntos sobre el mínimo oficial. Como la poda ajustada obtuvo 53,36 %, se compararon etiquetas y destilación desde el mismo checkpoint, `poda_56_ajuste.pth` (época 6 del ajuste). Ambas duraron 12 épocas con la misma semilla, aumentos y decaimiento cosenoidal desde 0,003. La segunda usó la ResNet-56 de cátedra con temperatura 2 y peso 0,25 en la pérdida. La destilación perdió 0,69 puntos de precisión int8 respecto del control con etiquetas.

### Selección y evaluación oficial

Se eligió la mayor precisión int8 entre los candidatos que cumplían los tres límites de recursos, con desempate por menor tamaño. En la frontera de Pareto de esta tanda (menor score y mayor precisión int8 en validación) quedaron `oro_4x4` en las épocas 50 y 55 con 46,68 % y 51,49 % respectivamente, y la continuación con etiquetas con 53,57 %. Sus scores fueron 0,03755, 0,03790 y 0,03837, calculados con la fórmula del evaluador a partir de los bytes y los MACs.

El finalista fue `continuacion_etiquetas.onnx`, de la época 10 de la continuación. Su 53,57 % en validación quedó por debajo de la meta de trabajo de 54,5 % y por encima del umbral oficial de 52 %. Se fijó la copia `candidato_oro.onnx` y se registró su SHA-256 antes de ejecutar el test. `evaluar.py --rapido` confirmó la interfaz, las operaciones compatibles y las métricas estructurales. La evaluación completa usó la configuración oficial de esp-ppq para ESP32-S3 en CPU, 512 imágenes de validación para calibrar y las 10.000 imágenes de test para medir precisión.

| Requisito de Oro | Límite | Resultado oficial |
|---|---:|---:|
| Precisión top-1 int8 | ≥ 52 % | **52,57 %** |
| Tamaño del espdl | ≤ 64 KB | **59,20 KB** (60.624 bytes) |
| MACs | ≤ 2.000.000 | **1.806.016** |
| Pico de activaciones | ≤ 16 KB | **10 KB** (10.240 bytes) |

**Alcanzó Oro** con 0,57 puntos porcentuales de margen sobre el mínimo de precisión. La precisión float oficial fue 54,14 %, una diferencia de 1,57 puntos frente a int8. El evaluador contó 30.860 parámetros en el ONNX simplificado. El pico se dio en la convolución de mezcla 1 × 1 del primer bloque separable (`/features/features.1/f/f.1/f.1.0/Conv`). El ONNX de entrega tiene el mismo SHA-256 que el finalista fijado.

`05ac35062b936f33f08a189c817aeea027dc09f5d1206ff3f44c9b836d1b26a4`

[ONNX de entrega](entregas/oro.onnx) · [Selección y SHA-256](salidas/oro_compacto_60_s0/seleccion.json) · [Evaluación oficial](salidas/oro_compacto_60_s0/evaluacion_oficial.json)

### Reproducción

La corrida completa se reproduce desde `evaluaciones/tp_cifar100` con el entorno del TP instalado. El script entrena, poda, compara en validación y fija el ONNX antes de la evaluación oficial. Para reproducir la comparación hasta la selección se puede omitir `--evaluar-test`.

~~~powershell
.\.venv\Scripts\python.exe -B experimento_oro.py --salidas salidas/repeticion_oro_compacto --evaluar-test
~~~

[Registro completo de validación](salidas/oro_compacto_60_s0/resultados.json) · [Salida de la corrida](salidas/oro_compacto_60_s0.log) · [Artefacto espdl](salidas/oro_compacto_60_s0/candidato_oro.espdl) · [Código de la corrida](experimento_oro.py)

## Cómo repetir las corridas

Desde `evaluaciones/tp_cifar100`, con las dependencias del TP instaladas. Las opciones `--salidas` deben apuntar a carpetas nuevas.

```powershell
$env:PYTHONHASHSEED = '0'
.\.venv\Scripts\python.exe -B evaluar.py baseline_resnet56.onnx --rapido
.\.venv\Scripts\python.exe -B experimento_bronce.py --salidas salidas/repeticion_rondas
.\.venv\Scripts\python.exe -B experimento_bronce.py --reanudar salidas/repeticion_rondas/ronda_4_8_20_40_extra.pth --epocas-extra 12 --lr-reanudar 0.003 --salidas salidas/repeticion_control
.\.venv\Scripts\python.exe -B experimento_bronce.py --reanudar salidas/repeticion_rondas/ronda_4_8_20_40_extra.pth --destilar --temperatura 4 --alpha 0.5 --epocas-extra 12 --lr-reanudar 0.003 --salidas salidas/repeticion_destilacion
.\.venv\Scripts\python.exe -B experimento_bronce.py --reanudar salidas/repeticion_rondas/ronda_3_10_20_40.pth --epocas-extra 20 --lr-reanudar 0.01 --salidas salidas/repeticion_10_canales
.\.venv\Scripts\python.exe -B experimento_bronce.py --reanudar baseline_resnet56.pth --podar-anchos 16 32 60 --epocas-extra 5 --lr-reanudar 0.003 --salidas salidas/repeticion_poda_60
.\.venv\Scripts\python.exe -B experimento_bronce.py --reanudar salidas/repeticion_poda_60/continuacion.pth --podar-anchos 16 32 56 --epocas-extra 5 --lr-reanudar 0.003 --salidas salidas/repeticion_poda_56
```

### Reproducción del promedio de checkpoints

Desde la carpeta del TP, ejecutar este bloque con los checkpoints de la separable de las secciones 11 y 13. El directorio de salida debe ser nuevo.

```powershell
$env:PYTHONHASHSEED = '0'
@'
from pathlib import Path
import json

import torch

from datos import augment, cargar_splits, normalizar
from entrenar import evaluar as evaluar_float
from evaluar import N_CALIB
from experimento_bronce import (
    cumple_recursos, guardar_candidato, recalibrar_batchnorm, validar_int8,
)
from modelos import construir

torch.set_num_threads(8)
torch.manual_seed(0)
raiz = Path("salidas")
salidas = raiz / "repeticion_promedio_55_60"
salidas.mkdir()
origenes = {
    "separable_ce_promedio_55_60": raiz / "bronce_desde_cero_60_s0",
    "separable_kd_promedio_55_60": raiz / "bronce_separable_kd_t2_a05_60_s0",
}

datos = cargar_splits()
xtr, _ = datos["train"]
xva, yva = datos["val"]
generador = torch.Generator().manual_seed(0)
indices = torch.randperm(len(xtr), generator=generador)[:8192]
train_bn = torch.cat([augment(lote) for lote in normalizar(xtr[indices]).split(128)])
xva = normalizar(xva)
del datos, xtr

registro = {"semilla": 0, "epocas_promediadas": [55, 60], "imagenes_batchnorm": len(train_bn),
            "candidatos": []}
for nombre, origen in origenes.items():
    rutas = [origen / f"bronce_separable_56_ep{epoca:03d}.pth" for epoca in (55, 60)]
    ck55, ck60 = [torch.load(ruta, map_location="cpu", weights_only=True) for ruta in rutas]
    cfg = ck60["cfg"]
    if cfg != ck55["cfg"]:
        raise ValueError("Las arquitecturas deben coincidir")
    promedio = {
        clave: (ck55["state_dict"][clave] + peso) * 0.5 if peso.is_floating_point() else peso
        for clave, peso in ck60["state_dict"].items()
    }
    modelo = construir(cfg)
    modelo.load_state_dict(promedio)
    modelo.to(memory_format=torch.channels_last)
    antes_bn = evaluar_float(modelo, xva[N_CALIB:], yva[N_CALIB:], bs=128)
    recalibrar_batchnorm(modelo, train_bn)
    despues_bn = evaluar_float(modelo, xva[N_CALIB:], yva[N_CALIB:], bs=128)
    candidato = guardar_candidato(
        salidas, nombre, modelo, cfg,
        {"val_float_antes_batchnorm": antes_bn, "val_float": despues_bn,
         "checkpoints_origen": [str(ruta) for ruta in rutas]},
    )
    validar_int8(salidas, candidato, xva, yva)
    candidato["cumple_recursos"] = cumple_recursos(candidato)
    registro["candidatos"].append(candidato)

(salidas / "resultados.json").write_text(
    json.dumps(registro, indent=2, ensure_ascii=False), encoding="utf-8"
)
'@ | .\.venv\Scripts\python.exe -B -
```

### Reconstrucción del checkpoint con bloques adicionales

Ejecutar este fragmento con el Python del entorno del TP, desde `evaluaciones/tp_cifar100`. Carga los pesos de la primera corrida, copia el stem y todos los bloques existentes y prepara dos bloques nuevos al final de la primera etapa.

```python
from pathlib import Path

import torch

from modelos import construir

torch.manual_seed(0)
checkpoint = torch.load(
    "salidas/repeticion_rondas/ronda_4_8_20_40_extra.pth",
    map_location="cpu",
    weights_only=True,
)
origen = construir(checkpoint["cfg"])
origen.load_state_dict(checkpoint["state_dict"])
cfg = {**checkpoint["cfg"], "stages": [("basic", 8, 5, 1, 1), *checkpoint["cfg"]["stages"][1:]]}
red = construir(cfg)
for i, capa in enumerate(origen.features):
    red.features[i if i <= 3 else i + 2].load_state_dict(capa.state_dict())
red.fc.load_state_dict(origen.fc.state_dict())
with torch.no_grad():
    for i in (4, 5):
        red.features[i].c2[1].weight.zero_()
        red.features[i].c2[1].bias.zero_()

salida = Path("salidas/repeticion_5_3_3.pth")
torch.save({"cfg": cfg, "state_dict": red.state_dict()}, salida)
```

```powershell
.\.venv\Scripts\python.exe -B experimento_bronce.py --reanudar salidas/repeticion_5_3_3.pth --epocas-extra 12 --lr-reanudar 0.003 --salidas salidas/repeticion_ajuste_5_3_3
```

### Reconstrucción y ajuste de la variante (10, 24, 36)

Este fragmento prepara el checkpoint de partida desde el mejor checkpoint de la poda gradual de 56 canales. Ejecutarlo con el Python del TP desde `evaluaciones/tp_cifar100`.

```python
import torch

from datos import cargar_splits, normalizar
from experimento_bronce import BLOQUES_RESNET20, recalibrar_batchnorm, transferir
from modelos import construir

torch.set_num_threads(4)
torch.manual_seed(0)
checkpoint = torch.load(
    "salidas/repeticion_poda_56/continuacion.pth",
    map_location="cpu",
    weights_only=True,
)
origen = construir(checkpoint["cfg"])
origen.load_state_dict(checkpoint["state_dict"])
red, cfg = transferir(origen, checkpoint["cfg"], BLOQUES_RESNET20, (10, 24, 36))
red.to(memory_format=torch.channels_last)
xtr = cargar_splits()["train"][0][:8192]
recalibrar_batchnorm(red, normalizar(xtr))
red.to(memory_format=torch.contiguous_format)
torch.save(
    {"cfg": cfg, "state_dict": red.state_dict()},
    "salidas/repeticion_redistribucion_24.pth",
)
```

```powershell
.\.venv\Scripts\python.exe -B experimento_bronce.py --reanudar salidas/repeticion_redistribucion_24.pth --epocas-extra 20 --lr-reanudar 0.01 --salidas salidas/repeticion_ajuste_redistribucion_24
```
