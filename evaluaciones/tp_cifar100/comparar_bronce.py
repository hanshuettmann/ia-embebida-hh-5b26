"""Entrena las arquitecturas del TP desde cero y mide sus checkpoints en validación."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

from datos import cargar_splits, normalizar
from entrenar import evaluar as evaluar_float
from evaluar import N_CALIB
from experimento_bronce import cumple_recursos, guardar_candidato, validar_int8
from modelos import construir


MODELOS = ("bronce_control", "bronce_separable_56")
MODELOS_ORO = ("oro_8x8", "oro_4x4")
NIVELES_MODELO = {
    "plata_separable_56": "Plata",
    "plata_reduccion_temprana": "Plata",
    **dict.fromkeys(MODELOS_ORO, "Oro"),
}
RAIZ = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salidas", type=Path, required=True, help="carpeta nueva para la corrida")
    parser.add_argument(
        "--modelo",
        choices=(*MODELOS, "bronce_separable_56_ancha", "bronce_etapa_media_28", *NIVELES_MODELO),
        help="entrena una sola arquitectura",
    )
    parser.add_argument("--destilar", action="store_true", help="usa el baseline como profesor")
    parser.add_argument("--temperatura", type=float, default=2.0)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--cutout", type=int, default=0, help="lado del cuadrado tapado en entrenamiento")
    parser.add_argument("--epocas", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hilos", type=int, default=8)
    args = parser.parse_args()
    if args.epocas < 1 or args.hilos < 1:
        parser.error("las épocas y los hilos deben ser positivos")

    if not 0 <= args.cutout <= 32:
        parser.error("--cutout debe estar entre 0 y 32")
    if args.destilar and (not 0 < args.temperatura < float("inf") or not 0 < args.alpha <= 1):
        parser.error("la temperatura debe ser positiva y finita, y alpha debe estar en (0, 1]")

    carpeta = args.salidas.resolve()
    carpeta.mkdir(parents=True)
    torch.set_num_threads(args.hilos)
    xva, yva = cargar_splits()["val"]
    xva = normalizar(xva)
    entorno = {**os.environ, "OMP_NUM_THREADS": str(args.hilos), "MKL_NUM_THREADS": str(args.hilos)}
    modelos = (args.modelo,) if args.modelo else MODELOS
    registro = {"epocas": args.epocas, "seed": args.seed, "hilos": args.hilos,
                "modelos": modelos, "cutout": args.cutout, "candidatos": []}
    opciones_cutout = ["--cutout", str(args.cutout)] if args.cutout else []
    opciones_kd = []
    if args.destilar:
        profesor = RAIZ / "baseline_resnet56.pth"
        opciones_kd = ["--teacher", str(profesor), "--T", str(args.temperatura),
                       "--alpha", str(args.alpha)]
        registro["destilacion"] = {"profesor": profesor.name, "temperatura": args.temperatura,
                                   "alpha": args.alpha}
    ruta_registro = carpeta / "resultados.json"
    temporal = ruta_registro.with_suffix(".tmp")

    for nombre in modelos:
        nivel = NIVELES_MODELO.get(nombre, "Bronce")
        print(f"Entrenando {nombre} desde cero ({args.epocas} épocas)", flush=True)
        subprocess.run(
            [sys.executable, "-B", "-u", str(RAIZ / "entrenar.py"), nombre,
             "--epocas", str(args.epocas), "--seed", str(args.seed),
             "--seed-datos", str(args.seed), "--guardar-checkpoints", "--salidas", str(carpeta),
             *opciones_cutout, *opciones_kd],
            check=True, env=entorno,
        )
        log = json.loads((carpeta / f"{nombre}.log.json").read_text(encoding="utf-8"))
        mejores = sorted(log["historia"], key=lambda punto: -punto["val"])[:3]
        for punto in mejores:
            nombre_epoca = f'{nombre}_ep{punto["epoca"]:03d}'
            checkpoint = torch.load(carpeta / f"{nombre_epoca}.pth", map_location="cpu", weights_only=True)
            cfg = checkpoint["cfg"]
            modelo = construir(cfg)
            modelo.load_state_dict(checkpoint["state_dict"])
            val_float = evaluar_float(modelo, xva[N_CALIB:], yva[N_CALIB:], bs=128)
            candidato = guardar_candidato(
                carpeta, nombre_epoca, modelo, cfg,
                {"modelo_entrenado": nombre, "epoca": punto["epoca"],
                 "val_float_completa": punto["val"], "val_float": val_float},
            )
            validar_int8(carpeta, candidato, xva, yva)
            candidato["cumple_recursos"] = cumple_recursos(candidato, nivel=nivel)
            registro["candidatos"].append(candidato)
            aptos = [c for c in registro["candidatos"] if c["cumple_recursos"]]
            mejor = max(aptos, key=lambda c: (c["val_int8"], -c["pesos_bytes"]), default=None)
            registro["seleccionado"] = mejor["nombre"] if mejor else None
            temporal.write_text(json.dumps(registro, indent=2, ensure_ascii=False), encoding="utf-8")
            temporal.replace(ruta_registro)

    print(f'Candidato seleccionado en validación: {registro["seleccionado"]}', flush=True)


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit(subprocess.call(
            [sys.executable, "-B", "-u", str(Path(__file__).resolve()), *sys.argv[1:]],
            env={**os.environ, "PYTHONHASHSEED": "0"},
        ))
    main()
