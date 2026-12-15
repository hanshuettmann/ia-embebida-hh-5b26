"""Entrena la separable ancha y la poda en dos rondas con ajuste fino."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

from datos import cargar_splits, normalizar
from entrenar import evaluar as evaluar_float
from evaluar import N_CALIB
from experimento_bronce import (ajustar, copiar_conv_bn, cumple_recursos,
                                guardar_candidato, indices_l1, validar_int8)
from modelos import construir


RAIZ = Path(__file__).resolve().parent
MODELO_ANCHO = "bronce_separable_56_ancha"
ANCHOS = (208, 192)


@torch.no_grad()
def podar_canales_internos(modelo, cfg, ancho, *, etapa=-1):
    """Conserva los canales con mayor norma L1 en la proyección de cada bloque."""
    etapas = list(cfg["stages"])
    indice = len(etapas) + etapa if etapa < 0 else etapa
    if not 0 <= indice < len(etapas):
        raise ValueError("la etapa de poda no existe")
    tipo, canales, bloques, stride, _ = etapas[indice][:5]
    if tipo != "ir" or bloques != 2 or stride != 1:
        raise ValueError("se esperan dos bloques residuales invertidos sin reducción")
    inicio = 1 + sum(config[2] for config in etapas[:indice])
    fin = inicio + bloques
    origen = modelo.features[inicio:fin]
    if any(len(bloque.f) != 3 or not 0 < ancho <= bloque.f[0][0].out_channels for bloque in origen):
        raise ValueError("el ancho interno debe ser positivo y caber en la expansión original")

    etapas[indice] = (*etapas[indice][:5], ancho)
    cfg_podado = {**cfg, "stages": etapas}
    podado = construir(cfg_podado)
    podado.features[:inicio].load_state_dict(modelo.features[:inicio].state_dict())
    podado.features[fin:].load_state_dict(modelo.features[fin:].state_dict())
    podado.fc.load_state_dict(modelo.fc.state_dict())
    externos = torch.arange(canales)
    grupo_depthwise = torch.arange(1)
    for viejo, nuevo in zip(origen, podado.features[inicio:fin]):
        internos = indices_l1(viejo.f[2][0].weight.transpose(0, 1), ancho)
        entradas = torch.arange(viejo.f[0][0].in_channels)
        copiar_conv_bn(viejo.f[0], nuevo.f[0], entradas, internos)
        copiar_conv_bn(viejo.f[1], nuevo.f[1], grupo_depthwise, internos)
        copiar_conv_bn(viejo.f[2], nuevo.f[2], internos, externos)
    return podado, cfg_podado


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salidas", type=Path, required=True, help="carpeta nueva para la corrida")
    parser.add_argument("--origen", type=Path, help="carpeta de un entrenamiento ancho ya terminado")
    parser.add_argument("--epocas", type=int, default=60, help="épocas de entrenamiento inicial")
    parser.add_argument("--epocas-ft", type=int, default=8, help="épocas de ajuste por recorte")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hilos", type=int, default=8)
    args = parser.parse_args()
    if min(args.epocas, args.epocas_ft, args.hilos) < 1:
        parser.error("las épocas y los hilos deben ser positivos")
    if args.origen is not None and not (args.origen / "resultados.json").is_file():
        parser.error("--origen debe contener los resultados del entrenamiento ancho")

    carpeta = args.salidas.resolve()
    carpeta.mkdir(parents=True)
    origen = args.origen.resolve() if args.origen else carpeta / "entrenamiento"
    if args.origen is None:
        subprocess.run(
            [sys.executable, "-B", "-u", str(RAIZ / "comparar_bronce.py"),
             "--modelo", MODELO_ANCHO, "--epocas", str(args.epocas), "--seed", str(args.seed),
             "--hilos", str(args.hilos), "--salidas", str(origen)],
            check=True,
        )
    registro_ancho = json.loads((origen / "resultados.json").read_text(encoding="utf-8"))
    candidatos = [c for c in registro_ancho["candidatos"] if c["modelo_entrenado"] == MODELO_ANCHO]
    if not candidatos:
        raise ValueError("no hay checkpoints cuantizados de la separable ancha")
    mejor_ancho = max(candidatos, key=lambda c: c["val_int8"])
    ruta_ancho = origen / f'{mejor_ancho["nombre"]}.pth'
    checkpoint = torch.load(ruta_ancho, map_location="cpu", weights_only=True)
    cfg = checkpoint["cfg"]
    modelo = construir(cfg)
    modelo.load_state_dict(checkpoint["state_dict"])
    print(f'Mejor red ancha: {mejor_ancho["nombre"]} ({mejor_ancho["val_int8"]:.2%} int8)', flush=True)

    lr = 0.003
    registro = {"origen": str(ruta_ancho), "epocas_ft": args.epocas_ft, "lr_ft": lr,
                "seed": args.seed, "candidatos": [mejor_ancho]}
    ruta = carpeta / "resultados.json"

    def registrar():
        aptos = [c for c in registro["candidatos"] if c["cumple_recursos"]]
        mejor = max(aptos, key=lambda c: (c["val_int8"], -c["pesos_bytes"]), default=None)
        registro["seleccionado"] = mejor["nombre"] if mejor else None
        temporal = ruta.with_suffix(".tmp")
        temporal.write_text(json.dumps(registro, indent=2, ensure_ascii=False), encoding="utf-8")
        temporal.replace(ruta)

    registrar()
    torch.set_num_threads(args.hilos)
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    datos = cargar_splits()
    train = normalizar(datos["train"][0].to(dispositivo)), datos["train"][1].to(dispositivo)
    val = normalizar(datos["val"][0].to(dispositivo)), datos["val"][1].to(dispositivo)
    del datos
    xva, yva = val[0].cpu(), val[1].cpu()

    for ancho in ANCHOS:
        print(f"Poda a {ancho} canales internos por bloque", flush=True)
        modelo, cfg = podar_canales_internos(modelo, cfg, ancho)
        torch.manual_seed(args.seed)
        metricas = ajustar(modelo, train, val, args.epocas_ft, dispositivo, lr=lr)
        metricas["val_float_completa"] = metricas["val_float"]
        metricas["val_float"] = evaluar_float(modelo, xva[N_CALIB:], yva[N_CALIB:], bs=128)
        metricas["canales_internos"] = ancho
        candidato = guardar_candidato(carpeta, f"poda_{ancho}", modelo, cfg, metricas)
        validar_int8(carpeta, candidato, xva, yva)
        candidato["cumple_recursos"] = cumple_recursos(candidato)
        registro["candidatos"].append(candidato)
        registrar()

    print(f'Candidato seleccionado en validación: {registro["seleccionado"]}', flush=True)


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit(subprocess.call(
            [sys.executable, "-B", "-u", str(Path(__file__).resolve()), *sys.argv[1:]],
            env={**os.environ, "PYTHONHASHSEED": "0"},
        ))
    main()
