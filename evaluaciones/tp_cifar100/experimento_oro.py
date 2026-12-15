"""Compara, poda y selecciona un modelo Oro con el split fijo del TP."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch

from comparar_bronce import MODELOS_ORO
from datos import cargar_splits, normalizar
from entrenar import evaluar
from evaluar import N_CALIB, NIVELES
from experimento_bronce import ajustar, cumple_recursos, guardar_candidato, validar_int8
from modelos import construir
from poda_bronce_separable import podar_canales_internos


RAIZ = Path(__file__).resolve().parent
NIVEL = "Oro"
ACC_MIN = next(nivel[-1] for nivel in NIVELES if nivel[0] == NIVEL)
OBJETIVO_VAL = 0.545
SEMILLA = 0
LR_FT = 0.003
ETAPA_PODA = 2


def leer_json(ruta):
    return json.loads(ruta.read_text(encoding="utf-8"))


def escribir_json(ruta, datos):
    temporal = ruta.with_suffix(".tmp")
    temporal.write_text(json.dumps(datos, indent=2, ensure_ascii=False), encoding="utf-8")
    temporal.replace(ruta)


def comparar(carpeta, nombre, hilos):
    for intento in range(1, 100):
        salida = carpeta / (nombre if intento == 1 else f"{nombre}_reintento_{intento}")
        resultados = salida / "resultados.json"
        if not salida.exists():
            subprocess.run(
                [sys.executable, "-B", "-u", str(RAIZ / "comparar_bronce.py"),
                 "--modelo", nombre, "--epocas", "60", "--seed", str(SEMILLA),
                 "--hilos", str(hilos), "--salidas", str(salida)],
                check=True,
            )
        if resultados.is_file():
            candidatos = leer_json(resultados)["candidatos"]
            if len(candidatos) == 3:
                return [{**punto, "onnx": f'{salida.name}/{punto["nombre"]}.onnx'}
                        for punto in candidatos]
    raise RuntimeError(f"No hay una corrida completa de {nombre}")


def mejor_candidato(candidatos):
    return max(candidatos, key=lambda punto: (punto["val_int8"], -punto["pesos_bytes"]),
               default=None)


def cargar_checkpoint(carpeta, punto):
    ruta = (carpeta / punto["onnx"]).with_suffix(".pth")
    checkpoint = torch.load(ruta, map_location="cpu", weights_only=True)
    cfg = checkpoint["cfg"]
    modelo = construir(cfg)
    modelo.load_state_dict(checkpoint["state_dict"])
    return modelo, cfg


def medir(carpeta, nombre, modelo, cfg, xva, yva, **metricas):
    modelo.to(memory_format=torch.channels_last)
    val_float = evaluar(modelo, xva[N_CALIB:], yva[N_CALIB:], bs=128)
    punto = guardar_candidato(carpeta, nombre, modelo, cfg, {**metricas, "val_float": val_float})
    validar_int8(carpeta, punto, xva, yva)
    punto.update(onnx=f"{nombre}.onnx", cumple_recursos=cumple_recursos(punto, nivel=NIVEL))
    return punto


def huella(ruta):
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def evaluar_final(carpeta, seleccion, hilos):
    candidato = carpeta / "candidato_oro.onnx"
    if huella(candidato) != seleccion["sha256"]:
        raise ValueError("El ONNX final no coincide con el SHA-256 registrado")

    oficial = carpeta / "evaluacion_oficial.json"
    if not oficial.is_file():
        temporal = oficial.with_suffix(".tmp")
        entorno = {**os.environ, "OMP_NUM_THREADS": str(hilos), "MKL_NUM_THREADS": str(hilos)}
        subprocess.run(
            [sys.executable, "-B", "-u", str(RAIZ / "evaluar.py"), str(candidato),
             "--device", "cpu", "--json", str(temporal)],
            env=entorno, check=True,
        )
        temporal.replace(oficial)

    resultado = leer_json(oficial)
    print(f'Accuracy oficial int8: {resultado["acc_int8"]:.2%}', flush=True)
    if NIVEL in resultado["niveles"]:
        entrega = RAIZ / "entregas" / "oro.onnx"
        if entrega.exists():
            if huella(entrega) != seleccion["sha256"]:
                raise FileExistsError(f"Ya existe una entrega diferente en {entrega}")
        else:
            temporal = entrega.with_suffix(".tmp")
            shutil.copyfile(candidato, temporal)
            temporal.replace(entrega)
        print(f"Oro confirmado. Entrega: {entrega}", flush=True)


def experimentar(carpeta, hilos, evaluar_test):
    ruta_seleccion = carpeta / "seleccion.json"
    if ruta_seleccion.is_file():
        seleccion = leer_json(ruta_seleccion)
        print(f'Finalista fijado: {seleccion["onnx"]} ({seleccion["val_int8"]:.2%})', flush=True)
        if evaluar_test:
            evaluar_final(carpeta, seleccion, hilos)
        return

    ruta_registro = carpeta / "resultados.json"
    if ruta_registro.is_file():
        registro = leer_json(ruta_registro)
        if registro["hilos"] != hilos:
            raise ValueError("Para retomar la corrida deben coincidir los hilos")
    else:
        puntos = [punto for nombre in MODELOS_ORO for punto in comparar(carpeta, nombre, hilos)]
        registro = {"seed": SEMILLA, "hilos": hilos, "objetivo_val": OBJETIVO_VAL,
                    "candidatos": puntos}
        escribir_json(ruta_registro, registro)

    candidatos = registro["candidatos"]
    iniciales = [punto for punto in candidatos if "experimento" not in punto]
    origen_poda = mejor_candidato(punto for punto in iniciales if punto["cumple_recursos"])
    if origen_poda is None:
        origen_poda = mejor_candidato(iniciales)

    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    datos = cargar_splits()
    xtr, ytr = datos["train"]
    xva, yva = datos["val"]
    del datos
    train = normalizar(xtr.to(dispositivo)), ytr.to(dispositivo)
    del xtr, ytr
    xva = normalizar(xva)
    val = xva.to(dispositivo), yva.to(dispositivo)

    def guardar_medicion(nombre, modelo, cfg, **metricas):
        punto = medir(carpeta, nombre, modelo, cfg, xva, yva, **metricas)
        candidatos.append(punto)
        escribir_json(ruta_registro, registro)
        return punto

    def ajustar_candidato(nombre, modelo, cfg, origen, epocas, experimento, profesor=None):
        existente = next((punto for punto in candidatos if punto["nombre"] == nombre), None)
        if existente is not None:
            return existente
        torch.manual_seed(SEMILLA)
        metricas = ajustar(modelo, train, val, epocas, dispositivo, lr=LR_FT,
                           profesor=profesor, temperatura=2.0, alpha=0.25)
        metricas["val_float_completa"] = metricas.pop("val_float")
        return guardar_medicion(nombre, modelo, cfg, origen=origen["onnx"], epocas=epocas,
                                experimento=experimento, **metricas)

    for ancho in (56, 48):
        nombre = f"poda_{ancho}_inicio"
        inicio = next((punto for punto in candidatos if punto["nombre"] == nombre), None)
        if inicio is None:
            modelo, cfg = cargar_checkpoint(carpeta, origen_poda)
            modelo, cfg = podar_canales_internos(modelo, cfg, ancho, etapa=ETAPA_PODA)
            inicio = guardar_medicion(nombre, modelo, cfg, origen=origen_poda["onnx"],
                                      experimento="poda", ancho_interno=ancho)
        modelo, cfg = cargar_checkpoint(carpeta, inicio)
        ajuste = ajustar_candidato(f"poda_{ancho}_ajuste", modelo, cfg, inicio, 8, "poda")
        apto = mejor_candidato(punto for punto in (inicio, ajuste) if punto["cumple_recursos"])
        if apto is not None:
            break
        origen_poda = mejor_candidato((inicio, ajuste))

    mejor = mejor_candidato(punto for punto in candidatos if punto["cumple_recursos"])
    if "origen_destilacion" in registro or (mejor is not None and mejor["val_int8"] < OBJETIVO_VAL):
        origen_kd = registro.get("origen_destilacion")
        if origen_kd is None:
            origen_kd = mejor["onnx"]
            registro["origen_destilacion"] = origen_kd
            escribir_json(ruta_registro, registro)
        origen = next(punto for punto in candidatos if punto["onnx"] == origen_kd)

        modelo, cfg = cargar_checkpoint(carpeta, origen)
        ajustar_candidato("continuacion_etiquetas", modelo, cfg, origen, 12, "continuacion")
        modelo, cfg = cargar_checkpoint(carpeta, origen)
        profesor = torch.load(RAIZ / "baseline_resnet56.pth", map_location="cpu", weights_only=True)
        red_profesora = construir(profesor["cfg"])
        red_profesora.load_state_dict(profesor["state_dict"])
        red_profesora.to(dispositivo, memory_format=torch.channels_last).eval()
        ajustar_candidato("continuacion_destilacion", modelo, cfg, origen, 12,
                          "destilacion", profesor=red_profesora)
        mejor = mejor_candidato(punto for punto in candidatos if punto["cumple_recursos"])

    registro["seleccionado"] = mejor["onnx"] if mejor is not None else None
    escribir_json(ruta_registro, registro)
    if mejor is None:
        print("Ningún candidato cumple los recursos de Oro.", flush=True)
        return
    print(f'Mejor candidato en validación: {mejor["onnx"]} ({mejor["val_int8"]:.2%} int8).',
          flush=True)
    if mejor["val_int8"] < ACC_MIN:
        print("La corrida se cierra en validación por debajo del mínimo de Oro.", flush=True)
        return

    candidato = carpeta / "candidato_oro.onnx"
    shutil.copyfile(carpeta / mejor["onnx"], candidato)
    seleccion = {**mejor, "sha256": huella(candidato)}
    escribir_json(ruta_seleccion, seleccion)
    if evaluar_test:
        evaluar_final(carpeta, seleccion, hilos)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salidas", type=Path, required=True, help="directorio de la corrida de Oro")
    parser.add_argument("--hilos", type=int, default=8)
    parser.add_argument("--evaluar-test", action="store_true", help="evalúa el finalista fijado en CPU")
    args = parser.parse_args()
    if args.hilos < 1:
        parser.error("--hilos debe ser positivo")

    torch.set_num_threads(args.hilos)
    carpeta = args.salidas.resolve()
    carpeta.mkdir(parents=True, exist_ok=True)
    # La creación exclusiva evita que dos procesos usen los mismos archivos de salida.
    bloqueo = carpeta / ".en_curso"
    with bloqueo.open("x", encoding="utf-8") as archivo:
        archivo.write(str(os.getpid()))
    try:
        experimentar(carpeta, args.hilos, args.evaluar_test)
    finally:
        bloqueo.unlink()


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit(subprocess.call(
            [sys.executable, "-B", "-u", str(Path(__file__).resolve()), *sys.argv[1:]],
            env={**os.environ, "PYTHONHASHSEED": "0"},
        ))
    main()
