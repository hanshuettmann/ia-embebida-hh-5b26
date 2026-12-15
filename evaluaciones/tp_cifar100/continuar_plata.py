"""Compara doce épocas adicionales desde un checkpoint de Plata en validación."""

from __future__ import annotations

import argparse
import json
from math import sqrt
import os
from pathlib import Path
import subprocess
import sys

import torch

from datos import cargar_splits, normalizar
from entrenar import evaluar
from evaluar import N_CALIB
from experimento_bronce import (ajustar, copiar_conv_bn, cumple_recursos, guardar_candidato,
                                validar_int8)
from modelos import construir


RAIZ = Path(__file__).resolve().parent
ORIGEN = RAIZ / "salidas/plata_separable_60_s0/plata_separable_56_ep060.pth"
EPOCAS = (4, 8, 12)
LR = 0.003
TEMPERATURA = 2.0
ALPHA = 0.5


@torch.no_grad()
def ampliar_bloque_intermedio(origen, cfg):
    """Agrega 16 canales a la primera rama separable de 16 × 16."""
    etapas = cfg["stages"]
    etapas_esperadas = [("basic", 20, 1, 2, 1), ("ir", 20, 2, 1, 1)]
    if list(map(tuple, etapas[2:4])) != etapas_esperadas:
        raise ValueError("se espera la etapa separable de 20 canales sin expansión")
    indice = 1 + sum(etapa[2] for etapa in etapas[:3])
    etapas_ampliadas = [
        *etapas[:3], ("ir", 20, 1, 1, 1, 36), ("ir", 20, 1, 1, 1), *etapas[4:],
    ]
    cfg_ampliado = {**cfg, "stages": etapas_ampliadas}
    ampliado = construir(cfg_ampliado)
    ampliado.features[:indice].load_state_dict(origen.features[:indice].state_dict())
    ampliado.features[indice + 1:].load_state_dict(origen.features[indice + 1:].state_dict())
    ampliado.fc.load_state_dict(origen.fc.state_dict())

    vieja = origen.features[indice].f
    expansion, depthwise, proyeccion = ampliado.features[indice].f
    canales = torch.arange(36) % 20
    # La entrada viene de una ReLU. La expansión copia sus canales y duplica 16 de ellos.
    expansion[0].weight.copy_(torch.eye(20)[canales, :, None, None])
    expansion[1].weight.fill_(sqrt(1 + expansion[1].eps))
    copiar_conv_bn(vieja[0], depthwise, torch.arange(1), canales)

    # Los canales extra ya tienen señal, pero sólo contribuyen cuando se ajusta la proyección.
    proyeccion[0].weight.zero_()
    proyeccion[0].weight[:, :20].copy_(vieja[1][0].weight)
    proyeccion[1].load_state_dict(vieja[1][1].state_dict())
    return ampliado, cfg_ampliado


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origen", type=Path, default=ORIGEN)
    parser.add_argument("--salidas", type=Path, required=True, help="directorio nuevo para la corrida")
    parser.add_argument("--destilar", action="store_true", help="usa la ResNet-56 de cátedra")
    parser.add_argument("--ampliar", action="store_true", help="amplía a 36 canales un bloque de 16 × 16")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hilos", type=int, default=8)
    args = parser.parse_args()
    if args.hilos < 1:
        parser.error("--hilos debe ser positivo")

    torch.set_num_threads(args.hilos)
    checkpoint = torch.load(args.origen, map_location="cpu", weights_only=True)
    cfg = checkpoint["cfg"]
    modelo = construir(cfg)
    modelo.load_state_dict(checkpoint["state_dict"])
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"

    profesor = None
    if args.destilar:
        ck_profesor = torch.load(RAIZ / "baseline_resnet56.pth", map_location="cpu", weights_only=True)
        profesor = construir(ck_profesor["cfg"])
        profesor.load_state_dict(ck_profesor["state_dict"])
        profesor.to(dispositivo, memory_format=torch.channels_last).eval()

    datos = cargar_splits()
    xtr, ytr = datos["train"]
    xva, yva = datos["val"]
    del datos
    train = normalizar(xtr.to(dispositivo)), ytr.to(dispositivo)
    del xtr, ytr
    xva = normalizar(xva)
    val = xva.to(dispositivo), yva.to(dispositivo)

    diferencia_logits = None
    if args.ampliar:
        ampliado, cfg = ampliar_bloque_intermedio(modelo, cfg)
        entradas = xva[-128:]
        with torch.inference_mode():
            logits = modelo.eval()(entradas)
            logits_ampliados = ampliado.eval()(entradas)
        torch.testing.assert_close(logits, logits_ampliados, rtol=1e-5, atol=1e-5)
        diferencia_logits = (logits - logits_ampliados).abs().max().item()
        print(f"Ampliación verificada con 128 imágenes. Diferencia máxima: {diferencia_logits:.3g}",
              flush=True)
        modelo = ampliado

    carpeta = args.salidas.resolve()
    carpeta.mkdir(parents=True)
    registro = {
        "origen": str(args.origen),
        "dispositivo_ajuste": dispositivo,
        "seed": args.seed,
        "hilos": args.hilos,
        "lr": LR,
        "epocas": EPOCAS,
        "candidatos": [],
    }
    if args.destilar:
        registro["destilacion"] = {
            "profesor": "baseline_resnet56.pth", "temperatura": TEMPERATURA, "alpha": ALPHA,
        }

    if args.ampliar:
        registro["ampliacion"] = {"canales_internos": 36, "diferencia_maxima_logits": diferencia_logits}

    def nombre_epoca(epoca):
        return f"extra_{epoca:02d}" if epoca else "inicio"

    def guardar_epoca(epoca, modelo_entrenado):
        if epoca in EPOCAS:
            pesos = {clave: tensor.detach().cpu() for clave, tensor in modelo_entrenado.state_dict().items()}
            torch.save({"cfg": cfg, "state_dict": pesos}, carpeta / f"{nombre_epoca(epoca)}.pth")

    def medir(epoca, red, val_completa):
        red.to(memory_format=torch.channels_last)
        val_float = evaluar(red, xva[N_CALIB:], yva[N_CALIB:], bs=128)
        candidato = guardar_candidato(
            carpeta, nombre_epoca(epoca), red, cfg,
            {"epocas_adicionales": epoca, "val_float": val_float, "val_float_completa": val_completa},
        )
        validar_int8(carpeta, candidato, xva, yva)
        candidato["cumple_recursos_plata"] = cumple_recursos(candidato, nivel="Plata")
        registro["candidatos"].append(candidato)
        aptos = [punto for punto in registro["candidatos"] if punto["cumple_recursos_plata"]]
        mejor = max(aptos, key=lambda punto: (punto["val_int8"], -punto["pesos_bytes"]), default=None)
        registro["seleccionado"] = mejor["nombre"] if mejor else None
        temporal = carpeta / "resultados.tmp"
        temporal.write_text(json.dumps(registro, indent=2, ensure_ascii=False), encoding="utf-8")
        temporal.replace(carpeta / "resultados.json")

    inicio = evaluar(modelo.to(memory_format=torch.channels_last), xva, yva, bs=128)
    medir(0, modelo, inicio)
    torch.manual_seed(args.seed)
    ajuste = ajustar(modelo, train, val, EPOCAS[-1], dispositivo, lr=LR, profesor=profesor,
                     temperatura=TEMPERATURA, alpha=ALPHA, al_final_epoca=guardar_epoca)
    registro["val_float_por_epoca"] = ajuste["val_por_epoca"]
    for epoca in EPOCAS:
        guardado = torch.load(carpeta / f"{nombre_epoca(epoca)}.pth", map_location="cpu", weights_only=True)
        modelo.load_state_dict(guardado["state_dict"])
        medir(epoca, modelo, ajuste["val_por_epoca"][epoca - 1])

    print(f'Mejor punto con recursos de Plata: {registro["seleccionado"]}', flush=True)


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit(subprocess.call(
            [sys.executable, "-B", "-u", str(Path(__file__).resolve()), *sys.argv[1:]],
            env={**os.environ, "PYTHONHASHSEED": "0"},
        ))
    main()
