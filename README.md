# IA Embebida

Repositorio del curso de Inteligencia Artificial Embebida, CEIA/CESE, FIUBA Posgrado.

El curso cubre técnicas de compresión de redes neuronales (cuantización, pruning,
factorización, NAS, knowledge distillation) y su despliegue en dispositivos de
recursos limitados.

## Ejercicios

Cada tema vive bajo `ejemplos/<tema>/` con su propio `pyproject.toml` y entorno
virtual.
El proyecto usa [uv](https://docs.astral.sh/uv/) como gestor de dependencias.
Al ejecutar `uv sync` se crea automáticamente el `.venv`.

| Carpeta | Framework |
|---------|-----------|
| `ejemplos/quantization/` | TensorFlow / QKeras |
| `ejemplos/pruning/` | PyTorch |
| `ejemplos/factorization/` | PyTorch |
| `ejemplos/optimization/` | PyTorch |
| `ejemplos/nas/` | PyTorch |
| `ejemplos/knowledge_distillation/` | PyTorch |
| `ejemplos/esp32-pipelines/` | PyTorch + esp-ppq + torchao + brevitas |

Instalar dependencias y correr un script:

```bash
cd ejemplos/pruning
uv sync
uv run python script01.py
```

Los scripts se numeran `script01.py`, `script02.py`,... dentro de cada carpeta,
ordenados de menor a mayor complejidad.
La carpeta `ejemplos/datasets/` es un caché compartido de datasets que se
descargan automáticamente la primera vez.

## Evaluaciones

Los trabajos prácticos viven bajo `evaluaciones/`. Cada uno trae su enunciado
(`ENUNCIADO.md` y `ENUNCIADO.pdf`), su `pyproject.toml` y el código que hace
falta para resolverlo y evaluarlo.

| Carpeta | Qué es |
|---------|--------|
| `evaluaciones/tp_cifar100/` | TP final: competencia de compresión sobre CIFAR-100, int8 simulado para ESP32-S3 |

Los modelos ONNX de los niveles Bronce, Plata y Oro se encuentran en la
carpeta [`entregas/`](evaluaciones/tp_cifar100/entregas/).

### Archivos del TP final

Archivos del TP agregados o actualizados

| Archivo | Descripción |
|---------|-------------|
| [`BITACORA_BRONCE.md`](evaluaciones/tp_cifar100/BITACORA_BRONCE.md) | Documenta el paso a paso para alcanzar Bronce, Plata y Oro, con los experimentos, resultados y comandos para repetirlos. |
| [`ARQUITECTURAS.md`](evaluaciones/tp_cifar100/ARQUITECTURAS.md) | Compara la ResNet-56 de la cátedra con los tres modelos finales y explica sus bloques y costos de inferencia. |
| [`modelos.py`](evaluaciones/tp_cifar100/modelos.py) | Define los bloques y las configuraciones de las redes probadas y permite exportarlas a ONNX. |
| [`entrenar.py`](evaluaciones/tp_cifar100/entrenar.py) | Entrena los modelos con etiquetas y destilación opcional. Permite guardar los pesos de las épocas medidas y fijar la semilla de los datos. |
| [`entregas/bronce.onnx`](evaluaciones/tp_cifar100/entregas/bronce.onnx) | Modelo final de Bronce, obtenido al promediar dos checkpoints de la red separable. |
| [`entregas/plata.onnx`](evaluaciones/tp_cifar100/entregas/plata.onnx) | Modelo final de Plata, con bloques separables en 32 × 32 y 16 × 16, y ajuste fino adicional. |
| [`entregas/oro.onnx`](evaluaciones/tp_cifar100/entregas/oro.onnx) | Modelo final de Oro, con reducción espacial desde la primera convolución y poda de canales internos. |
| [`presentacion.html`](evaluaciones/tp_cifar100/presentacion.html) | Presentación final del TP. Resume los experimentos y los resultados de la evaluación oficial. |

### Cómo reproducir los ONNX de entrega

Desde la raíz del repositorio, prepará el entorno del TP.

```bash
cd evaluaciones/tp_cifar100
uv sync
```

Ejecutá los comandos del nivel que quieras reproducir desde esa carpeta. Usá
directorios nuevos dentro de `salidas/`. El entrenamiento genera los checkpoints
que usan los pasos siguientes. La selección de modelos se hace en validación.

#### Bronce

Se entrena desde cero la arquitectura con convoluciones separables durante 60
épocas. Se promedian los pesos de las épocas 55 y 60 y se recalibran las
estadísticas de BatchNorm con imágenes de entrenamiento antes de exportar.

```bash
uv run python comparar_bronce.py --modelo bronce_separable_56 --epocas 60 --seed 0 --hilos 8 --salidas salidas/repro_bronce_train
uv run python promediar_checkpoints.py --origen salidas/repro_bronce_train --salidas salidas/repro_bronce
```

El ONNX se guarda en `salidas/repro_bronce/bronce.onnx`.

#### Plata

La arquitectura reemplaza más bloques convencionales por bloques separables
para reducir las operaciones. Se entrena durante 60 épocas y se ajusta durante
12 épocas más con etiquetas. El modelo entregado corresponde a la cuarta época
del ajuste.

```bash
uv run python comparar_bronce.py --modelo plata_separable_56 --epocas 60 --seed 0 --hilos 8 --salidas salidas/repro_plata_train
uv run python continuar_plata.py --origen salidas/repro_plata_train/plata_separable_56_ep060.pth --salidas salidas/repro_plata --seed 0 --hilos 8
```

El ONNX correspondiente a `entregas/plata.onnx` se guarda en
`salidas/repro_plata/extra_04.onnx`.

#### Oro

El script entrena dos variantes compactas, aplica poda estructurada y hace el
ajuste fino. En la corrida de entrega, el finalista salió de la variante de
8 × 8, con poda de 64 a 56 canales internos y una continuación con etiquetas.

```bash
uv run python experimento_oro.py --salidas salidas/repro_oro --hilos 8
```

El script exporta el finalista seleccionado en validación a
`salidas/repro_oro/candidato_oro.onnx`.

## Presentación

Desde la raíz del repositorio, en PowerShell o con Python 3 en el `PATH`:

```powershell
python run_presentation.py
```

En Git Bash o en Linux también podés usar:

```bash
bash run_presentation.sh
```

El lanzador busca un puerto libre a partir del 8000 y abre la presentación en
el navegador predeterminado. Si no se abre, copiá la dirección HTTP que muestra
la terminal. Reveal.js necesita ese servidor local para cargar las secciones.
Presioná `Ctrl+C` para detenerlo.
