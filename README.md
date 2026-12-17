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
