"""Poda interna de los bloques convencionales de la separable de Bronce."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

from datos import cargar_splits, normalizar
from entrenar import evaluar
from evaluar import N_CALIB
from experimento_bronce import (ajustar, copiar_conv_bn, cumple_recursos, guardar_candidato,
                                indices_l1, validar_int8)
from modelos import construir


ORIGEN = Path(__file__).resolve().parent / (
    "salidas/bronce_promedio_ep55_ep60_s0/separable_ce_promedio_55_60.pth"
)
PRIMER_RECORTE = (8, 18, 56)


def anchos_internos(cfg):
    return tuple(etapa[5] if len(etapa) == 6 else etapa[1]
                 for etapa in cfg["stages"] if etapa[0] == "basic")


@torch.no_grad()
def podar_internos(origen, cfg, anchos):
    """Recorta los canales entre las dos convoluciones, con los mismos índices en ambas."""
    actuales = anchos_internos(cfg)
    if len(anchos) != len(actuales) or any(not 0 < nuevo <= actual
                                           for nuevo, actual in zip(anchos, actuales)):
        raise ValueError("cada ancho interno debe estar entre 1 y el ancho actual")

    anchos_por_etapa = iter(anchos)
    etapas = [(*etapa[:5], next(anchos_por_etapa)) if etapa[0] == "basic" else etapa
              for etapa in cfg["stages"]]
    cfg_podado = {**cfg, "stages": etapas}
    podado = construir(cfg_podado)
    podado.features[0].load_state_dict(origen.features[0].state_dict())
    podado.fc.load_state_dict(origen.fc.state_dict())

    indice = 1
    for tipo, _, cantidad, *_ in etapas:
        for viejo, nuevo in zip(origen.features[indice:indice + cantidad],
                                podado.features[indice:indice + cantidad]):
            if tipo != "basic" or viejo.c1[0].out_channels == nuevo.c1[0].out_channels:
                nuevo.load_state_dict(viejo.state_dict())
                continue

            # Priorizamos los canales más usados por la segunda convolución.
            internos = indices_l1(viejo.c2[0].weight.transpose(0, 1), nuevo.c1[0].out_channels)
            entradas = torch.arange(viejo.c1[0].in_channels)
            salidas = torch.arange(viejo.c2[0].out_channels)
            copiar_conv_bn(viejo.c1, nuevo.c1, entradas, internos)
            copiar_conv_bn(viejo.c2, nuevo.c2, internos, salidas)
            if viejo.atajo is not None:
                nuevo.atajo.load_state_dict(viejo.atajo.state_dict())
        indice += cantidad

    podado.features[indice:].load_state_dict(origen.features[indice:].state_dict())
    return podado, cfg_podado


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origen", type=Path, default=ORIGEN)
    parser.add_argument("--salidas", type=Path, required=True, help="directorio nuevo para la corrida")
    parser.add_argument("--ronda", nargs=3, type=int, action="append", metavar=("A", "B", "C"),
                        help="anchos internos de los tres grupos de bloques convencionales")
    parser.add_argument("--epocas-ft", type=int, default=8)
    parser.add_argument("--lr-ft", type=float, default=0.003)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hilos", type=int, default=8)
    args = parser.parse_args()
    if args.epocas_ft < 1 or args.hilos < 1 or args.lr_ft <= 0:
        parser.error("las épocas, los hilos y la tasa de aprendizaje deben ser positivos")

    torch.set_num_threads(args.hilos)
    checkpoint = torch.load(args.origen, map_location="cpu", weights_only=True)
    cfg = checkpoint["cfg"]
    modelo = construir(cfg)
    modelo.load_state_dict(checkpoint["state_dict"])
    rondas = args.ronda or [PRIMER_RECORTE]
    actual = anchos_internos(cfg)
    for ronda in rondas:
        if (len(ronda) != len(actual) or tuple(ronda) == tuple(actual)
                or any(not 0 < nuevo <= anterior for nuevo, anterior in zip(ronda, actual))):
            parser.error(f"{ronda} debe reducir al menos un ancho interno de {actual}")
        actual = ronda

    carpeta = args.salidas.resolve()
    carpeta.mkdir(parents=True)
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    datos = cargar_splits()
    xtr, ytr = datos["train"]
    xva, yva = datos["val"]
    del datos
    train = normalizar(xtr.to(dispositivo)), ytr.to(dispositivo)
    xva = normalizar(xva)
    val = xva.to(dispositivo), yva.to(dispositivo)
    xmedir, ymedir = xva[N_CALIB:], yva[N_CALIB:]
    del xtr, ytr

    punto_partida = evaluar(modelo.to(memory_format=torch.channels_last), xmedir, ymedir, bs=128)
    registro = {
        "origen": str(args.origen),
        "val_float_origen": punto_partida,
        "epocas_ft": args.epocas_ft,
        "lr_ft": args.lr_ft,
        "seed": args.seed,
        "hilos": args.hilos,
        "dispositivo_ajuste": dispositivo,
        "candidatos": [],
    }
    ruta = carpeta / "resultados.json"
    for ronda in rondas:
        nombre = "poda_" + "_".join(map(str, ronda))
        print(f"Poda interna a {tuple(ronda)} canales", flush=True)
        modelo, cfg = podar_internos(modelo, cfg, ronda)
        modelo.to(memory_format=torch.channels_last)
        antes = evaluar(modelo, xmedir, ymedir, bs=128)
        print(f"  Float recién podado, en las 4488 imágenes: {antes:.2%}", flush=True)
        torch.manual_seed(args.seed)
        metricas = ajustar(modelo, train, val, args.epocas_ft, dispositivo, lr=args.lr_ft)
        metricas.update(
            anchos_internos=tuple(ronda),
            val_float_completa=metricas["val_float"],
            val_float_antes_ajuste=antes,
            val_float=evaluar(modelo, xmedir, ymedir, bs=128),
        )
        candidato = guardar_candidato(carpeta, nombre, modelo, cfg, metricas)
        validar_int8(carpeta, candidato, xva, yva)
        candidato["cumple_recursos_plata"] = cumple_recursos(candidato, nivel="Plata")
        registro["candidatos"].append(candidato)
        temporal = ruta.with_suffix(".tmp")
        temporal.write_text(json.dumps(registro, indent=2, ensure_ascii=False), encoding="utf-8")
        temporal.replace(ruta)


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit(subprocess.call(
            [sys.executable, "-B", "-u", str(Path(__file__).resolve()), *sys.argv[1:]],
            env={**os.environ, "PYTHONHASHSEED": "0"},
        ))
    main()
