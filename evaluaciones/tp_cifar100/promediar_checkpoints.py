"""Promedia los checkpoints de las épocas 55 y 60 y exporta un modelo separable."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

from datos import augment, cargar_splits, normalizar
from entrenar import evaluar as evaluar_float
from evaluar import N_CALIB
from experimento_bronce import (
    cumple_recursos, guardar_candidato, recalibrar_batchnorm, validar_int8,
)
from modelos import construir


MODELOS = {
    "bronce_separable_56": ("Bronce", "bronce"),
    "plata_separable_56": ("Plata", "plata_promedio_55_60"),
}
EPOCAS = (55, 60)
SEMILLA = 0
IMAGENES_BN = 8192
LOTE = 128
HILOS = 8


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origen", type=Path, required=True, help="carpeta con los checkpoints")
    parser.add_argument("--salidas", type=Path, required=True, help="carpeta nueva para el resultado")
    parser.add_argument("--modelo", choices=MODELOS, default="bronce_separable_56",
                        help="prefijo de los checkpoints (por defecto, bronce_separable_56)")
    args = parser.parse_args()

    rutas = [args.origen / f"{args.modelo}_ep{epoca:03d}.pth" for epoca in EPOCAS]
    for ruta in rutas:
        if not ruta.is_file():
            parser.error(f"falta el checkpoint {ruta}")

    torch.set_num_threads(HILOS)
    torch.manual_seed(SEMILLA)
    ck55, ck60 = [torch.load(ruta, map_location="cpu", weights_only=True) for ruta in rutas]
    cfg = ck60["cfg"]
    if ck55["cfg"] != cfg:
        parser.error("los checkpoints deben tener la misma arquitectura")

    salidas = args.salidas.resolve()
    try:
        salidas.mkdir(parents=True)
    except FileExistsError:
        parser.error(f"elegí una carpeta de salida nueva: {salidas}")

    datos = cargar_splits()
    xtr, _ = datos["train"]
    xva, yva = datos["val"]
    generador = torch.Generator().manual_seed(SEMILLA)
    indices = torch.randperm(len(xtr), generator=generador)[:IMAGENES_BN]
    train_bn = torch.cat([augment(lote) for lote in normalizar(xtr[indices]).split(LOTE)])
    xva = normalizar(xva)
    del datos, xtr

    # Los contadores enteros se copian de la época 60.
    promedio = {
        clave: (ck55["state_dict"][clave] + peso) * 0.5 if peso.is_floating_point() else peso
        for clave, peso in ck60["state_dict"].items()
    }
    modelo = construir(cfg).to(memory_format=torch.channels_last)
    modelo.load_state_dict(promedio)
    xmedir, ymedir = xva[N_CALIB:], yva[N_CALIB:]
    antes_bn = evaluar_float(modelo, xmedir, ymedir, bs=LOTE)
    recalibrar_batchnorm(modelo, train_bn)
    despues_bn = evaluar_float(modelo, xmedir, ymedir, bs=LOTE)
    nivel, nombre = MODELOS[args.modelo]
    candidato = guardar_candidato(
        salidas, nombre, modelo, cfg,
        {"val_float_antes_batchnorm": antes_bn, "val_float": despues_bn,
         "checkpoints_origen": [str(ruta) for ruta in rutas]},
    )
    validar_int8(salidas, candidato, xva, yva)
    candidato["cumple_recursos"] = cumple_recursos(candidato, nivel=nivel)
    registro = {
        "semilla": SEMILLA,
        "epocas_promediadas": EPOCAS,
        "imagenes_batchnorm": len(train_bn),
        "candidatos": [candidato],
    }
    (salidas / "resultados.json").write_text(
        json.dumps(registro, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    print(f"ONNX exportado en {salidas / (nombre + '.onnx')}", flush=True)


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit(subprocess.call(
            [sys.executable, "-B", "-u", str(Path(__file__).resolve()), *sys.argv[1:]],
            env={**os.environ, "PYTHONHASHSEED": "0"},
        ))
    main()
