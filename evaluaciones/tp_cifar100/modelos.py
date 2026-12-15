"""
Modelos del TP.

`construir(cfg)` arma una CNN a partir de una configuración declarativa, para
describir arquitecturas sin escribir una clase por modelo.

    cfg = {
        "stem": (canales, stride),                  # conv 3x3 + BN + ReLU
        "stages": [(tipo, canales, n_bloques, stride, expansion), ...],
        "head": canales | None,                     # conv 1x1 antes del pooling (opcional)
    }

Tipos de bloque:
  - "basic": bloque residual de ResNet (conv3x3-BN-ReLU-conv3x3-BN + atajo).
             El atajo es una conv 1x1 + BN cuando cambia la forma (opción B:
             ESP-DL no tiene el zero-padding por canales de la opción A).
             El sexto valor opcional fija los canales entre las dos convoluciones.
  - "ir":    inverted residual de MobileNetV2 (1x1 expand → dw3x3 → 1x1 project).
             La tupla de etapa admite un sexto valor opcional para fijar los canales internos.
  - "dws":   depthwise separable (dw3x3 → 1x1), sin atajo.

Pueden usar cualquier arquitectura: esto es sólo una ayuda. El baseline
(ResNet-56) está definido acá.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def conv_bn(cin, cout, k=3, s=1, g=1, act=True):
    """Devuelve una convolución 2D seguida de BatchNorm y, si se pide, ReLU.

    cin y cout son los canales de entrada y salida. k es el tamaño del
    filtro, s es el stride, g es la cantidad de grupos y act habilita ReLU.
    """
    # cin y cout son los canales de entrada y salida. k es el tamaño del filtro y s es el stride.
    # El padding k // 2 conserva la resolución con filtros impares y stride 1.
    # BatchNorm aporta el término de desplazamiento, por eso la convolución usa bias=False.
    capas = [nn.Conv2d(cin, cout, k, s, k // 2, groups=g, bias=False), nn.BatchNorm2d(cout)]
    if act:
        capas.append(nn.ReLU(inplace=True))
    return nn.Sequential(*capas)


class Basic(nn.Module):
    """Bloque residual con dos convoluciones 3x3 y un atajo que adapta la forma."""

    def __init__(self, cin, cout, s, exp=1, canales_internos=None):
        super().__init__()
        # El camino principal usa dos convoluciones 3x3 con una ReLU entre ellas.
        mid = cout if canales_internos is None else canales_internos
        self.c1 = conv_bn(cin, mid, 3, s)
        self.c2 = conv_bn(mid, cout, 3, 1, act=False)
        # Si cambia la forma, una convolución 1x1 adapta el atajo antes de la suma.
        self.atajo = None if (s == 1 and cin == cout) else conv_bn(cin, cout, 1, s, act=False)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        # El atajo conserva información de la entrada y se suma antes de aplicar ReLU.
        r = x if self.atajo is None else self.atajo(x)
        return self.relu(self.c2(self.c1(x)) + r)


class InvRes(nn.Module):
    """Bloque residual invertido con expansión opcional y filtrado por canal."""

    def __init__(self, cin, cout, s, exp=4, canales_internos=None):
        super().__init__()
        # La poda puede fijar el ancho interno sin cambiar los canales de salida.
        mid = cin * exp if canales_internos is None else canales_internos
        capas = []
        if exp != 1 or canales_internos is not None:
            capas.append(conv_bn(cin, mid, 1))
        # Con g=mid hay un grupo por canal: la 3x3 filtra cada canal por separado.
        # La última 1x1 mezcla los canales y los lleva a cout sin aplicar ReLU.
        capas += [conv_bn(mid, mid, 3, s, g=mid), conv_bn(mid, cout, 1, act=False)]
        self.f = nn.Sequential(*capas)
        # La suma residual se puede hacer cuando se mantienen la resolución y los canales.
        self.res = s == 1 and cin == cout

    def forward(self, x):
        y = self.f(x)
        return x + y if self.res else y


class DWS(nn.Module):
    """Bloque separable que filtra cada canal y luego los combina con una 1x1."""

    def __init__(self, cin, cout, s, exp=1):
        super().__init__()
        # La 3x3 filtra por canal y la 1x1 combina canales para obtener cout salidas.
        # Este bloque devuelve el resultado de esas capas directamente, sin atajo.
        self.f = nn.Sequential(conv_bn(cin, cin, 3, s, g=cin), conv_bn(cin, cout, 1))

    def forward(self, x):
        return self.f(x)


# Asocia los nombres usados en la configuración con las clases de cada bloque.
BLOQUES = {"basic": Basic, "ir": InvRes, "dws": DWS}


class Red(nn.Module):
    """CNN que arma sus capas desde cfg y devuelve un logit por clase e imagen."""

    def __init__(self, cfg: dict, num_clases: int = 100):
        super().__init__()
        # El stem recibe 3 canales RGB. c registra el ancho de salida de la capa anterior.
        c, s = cfg["stem"]
        capas = [conv_bn(3, c, 3, s)]
        for tipo, cout, n, stride, exp, *opciones in cfg["stages"]:
            for i in range(n):
                # El stride de la etapa se aplica al primer bloque. Los demás conservan la resolución.
                capas.append(BLOQUES[tipo](c, cout, stride if i == 0 else 1, exp, *opciones))
                c = cout
        # La convolución 1x1 opcional ajusta los canales justo antes del promedio global.
        if cfg.get("head"):
            capas.append(conv_bn(c, cfg["head"], 1))
            c = cfg["head"]
        self.features = nn.Sequential(*capas)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(c, num_clases)

    def forward(self, x):
        # El promedio global reduce cada mapa a un valor. La capa lineal devuelve un logit por clase.
        x = self.pool(self.features(x))
        return self.fc(torch.flatten(x, 1))


def resnet_cifar(n: int, anchos=(16, 32, 64)) -> dict:
    """ResNet de He et al. para CIFAR: profundidad 6n+2."""
    # Cada etapa tiene n bloques. La segunda y la tercera reducen la resolución a la mitad.
    a, b, c = anchos
    return {"stem": (a, 1), "stages": [("basic", a, n, 1, 1), ("basic", b, n, 2, 1), ("basic", c, n, 2, 1)]}


# entrenar.py usa estos nombres para elegir la arquitectura que va a construir.
CONFIGS: dict[str, dict] = {
    # Baseline provisto (y teacher para KD).
    "resnet56": resnet_cifar(9),
    "resnet20": resnet_cifar(3),
    "bronce_control": resnet_cifar(3, (8, 20, 40)),
    "bronce_separable_56": {
        "stem": (8, 1),
        "stages": [
            ("basic", 8, 3, 1, 1),
            ("basic", 20, 3, 2, 1),
            ("basic", 56, 1, 2, 1),
            ("ir", 56, 2, 1, 2),
        ],
    },
}


CONFIGS["bronce_separable_56_ancha"] = {
    **CONFIGS["bronce_separable_56"],
    "stages": [*CONFIGS["bronce_separable_56"]["stages"][:-1], ("ir", 56, 2, 1, 4)],
}


CONFIGS["bronce_etapa_media_28"] = {
    "stem": (16, 1),
    "stages": [
        ("basic", 28, 3, 2, 1),
        ("basic", 48, 1, 2, 1),
        ("ir", 48, 3, 1, 2),
    ],
}


CONFIGS["plata_separable_56"] = {
    "stem": (8, 1),
    "stages": [
        ("basic", 8, 1, 1, 1),
        ("ir", 8, 2, 1, 1),
        ("basic", 20, 1, 2, 1),
        ("ir", 20, 2, 1, 1),
        ("basic", 56, 1, 2, 1),
        ("ir", 56, 2, 1, 2),
    ],
}


CONFIGS["plata_reduccion_temprana"] = {
    "stem": (8, 2),
    "stages": [
        ("basic", 8, 3, 1, 1),
        ("basic", 16, 3, 1, 1),
        ("basic", 52, 1, 2, 1),
        ("ir", 52, 2, 1, 2),
    ],
}


# Las dos variantes prueban cuánto aporta mantener la resolución de 8 × 8.
for nombre, stride in (("oro_8x8", 1), ("oro_4x4", 2)):
    CONFIGS[nombre] = {
        "stem": (16, 2),
        "stages": [
            ("dws", 24, 1, 1, 1),
            ("basic", 32, 1, 2, 1, 16),
            ("ir", 32, 2, 1, 2),
            ("dws", 48, 1, stride, 1),
            ("ir", 48, 2, 1, 1),
        ],
    }


def construir(nombre_o_cfg, num_clases: int = 100) -> Red:
    """Construye una red a partir de un nombre en CONFIGS o un diccionario cfg.

    num_clases indica cuántos logits devuelve la red por imagen (100 por defecto).
    """
    # Se puede pasar el nombre de un modelo registrado o una configuración propia.
    cfg = CONFIGS[nombre_o_cfg] if isinstance(nombre_o_cfg, str) else nombre_o_cfg
    return Red(cfg, num_clases)


def exportar_onnx(modelo: nn.Module, ruta, opset: int = 13) -> None:
    """Exporta con la entrada fija [1,3,32,32], como la espera evaluar.py."""
    # El modo evaluación usa las estadísticas de BatchNorm aprendidas durante el entrenamiento.
    modelo = modelo.eval().cpu()
    # El tensor de ejemplo fija la forma del ONNX: lote 1, RGB y resolución 32x32.
    x = torch.randn(1, 3, 32, 32)
    torch.onnx.export(modelo, x, str(ruta), input_names=["input"], output_names=["logits"],
                      opset_version=opset, do_constant_folding=True, dynamo=False)
