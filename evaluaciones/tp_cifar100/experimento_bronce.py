"""Primer experimento de Bronce: reducción de profundidad, poda L1 y ajuste fino."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import onnx
import torch
from torch.nn import functional as F

from datos import augment, batches, cargar_splits, normalizar
from entrenar import combinar_perdidas_kd
from entrenar import evaluar as accuracy_val
from evaluar import N_CALIB, NIVELES, accuracy_ppq, cuantizar, silencio, simplificar
from modelos import construir, exportar_onnx, resnet_cifar


RAIZ = Path(__file__).resolve().parent
ANCHOS_BASE = (16, 32, 64)
BLOQUES_BASE = tuple(range(9))
BLOQUES_RESNET20 = (0, 4, 8)
ANCHOS_PODA = ((14, 28, 56), (12, 24, 48), (10, 20, 40), (8, 20, 40))
ACC_MIN = next(n[-1] for n in NIVELES if n[0] == "Bronce")
ACC_OBJETIVO_VAL = 0.65


def indices_l1(pesos, cantidad):
    """Selecciona los filtros de mayor norma L1 y conserva su orden en la capa."""
    normas = pesos.abs().flatten(1).sum(dim=1)
    return normas.argsort(descending=True, stable=True)[:cantidad].sort().values


def copiar_conv_bn(origen, destino, entradas, salidas):
    conv, bn = origen[:2]
    nueva_conv, nueva_bn = destino[:2]
    nueva_conv.weight.copy_(conv.weight[salidas][:, entradas])
    for nombre in ("weight", "bias", "running_mean", "running_var"):
        getattr(nueva_bn, nombre).copy_(getattr(bn, nombre)[salidas])
    nueva_bn.num_batches_tracked.copy_(bn.num_batches_tracked)


@torch.no_grad()
def transferir(origen, cfg_origen, bloques, anchos):
    """Recorta los tensores reales de la ResNet y adapta sus conexiones."""
    cfg = resnet_cifar(len(bloques), anchos)
    destino = construir(cfg)
    rgb = torch.arange(3)
    primer_stem = origen.features[0]
    canales = indices_l1(primer_stem[0].weight, anchos[0])
    copiar_conv_bn(primer_stem, destino.features[0], rgb, canales)
    n_origen = cfg_origen["stages"][0][2]

    for etapa, ancho in enumerate(anchos):
        inicio = 1 + etapa * n_origen
        primer_atajo = origen.features[inicio].atajo
        # El stem o la proyección de entrada fija los canales de toda la etapa.
        # Los atajos identidad y las salidas de c2 comparten ese orden.
        if primer_atajo is not None:
            canales_etapa = indices_l1(primer_atajo[0].weight[:, canales], ancho)
        else:
            canales_etapa = canales

        for posicion, bloque in enumerate(bloques):
            viejo = origen.features[inicio + bloque]
            nuevo = destino.features[1 + etapa * len(bloques) + posicion]
            internos = indices_l1(viejo.c1[0].weight[:, canales], ancho)
            copiar_conv_bn(viejo.c1, nuevo.c1, canales, internos)
            copiar_conv_bn(viejo.c2, nuevo.c2, internos, canales_etapa)
            if viejo.atajo is not None:
                copiar_conv_bn(viejo.atajo, nuevo.atajo, canales, canales_etapa)
            canales = canales_etapa

    destino.fc.weight.copy_(origen.fc.weight[:, canales])
    destino.fc.bias.copy_(origen.fc.bias)
    return destino, cfg


def verificar_transferencia(baseline, cfg, x_val):
    copia, _ = transferir(baseline, cfg, BLOQUES_BASE, ANCHOS_BASE)
    with torch.inference_mode():
        entrada = normalizar(x_val[:8])
        torch.testing.assert_close(copia.eval()(entrada), baseline.eval()(entrada))


def ajustar(modelo, train, val, epocas, dispositivo, lr=0.01, *,
            profesor=None, temperatura=4.0, alpha=0.5, al_final_epoca=None):
    """Ajusta los pesos y conserva la época con mejor top-1 float en validación."""
    xtr, ytr = train
    xva, yva = val
    modelo.to(dispositivo, memory_format=torch.channels_last)
    antes = accuracy_val(modelo, xva, yva, bs=128)
    print(f"  Validación float antes de ajustar: {antes:.2%}", flush=True)
    mejor = antes
    historia = []
    mejores_pesos = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
    opt = torch.optim.SGD(modelo.parameters(), lr=lr, momentum=0.9, nesterov=True,
                          weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epocas, 1))
    amp = dispositivo == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)

    for epoca in range(1, epocas + 1):
        modelo.train()
        for xb, yb in batches(xtr, ytr, 128, shuffle=True):
            xb = augment(xb).contiguous(memory_format=torch.channels_last)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits = modelo(xb)
                loss = F.cross_entropy(logits, yb)
                if profesor is not None:
                    with torch.no_grad():
                        logits_profesor = profesor(xb)
                    loss = combinar_perdidas_kd(logits, logits_profesor, loss, temperatura, alpha)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()
        acc = accuracy_val(modelo, xva, yva, bs=128)
        historia.append(acc)
        print(f"  Época {epoca:2d}/{epocas}: val float {acc:.2%}", flush=True)
        if acc > mejor:
            mejor = acc
            mejores_pesos = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}

        if al_final_epoca is not None:
            al_final_epoca(epoca, modelo)

    modelo.cpu().load_state_dict(mejores_pesos)
    epoca_mejor = historia.index(mejor) + 1 if mejor > antes else 0
    return {"val_antes": antes, "val_float": mejor, "val_por_epoca": historia,
            "epoca_mejor": epoca_mejor}


def guardar_candidato(carpeta, nombre, modelo, cfg, metricas):
    ruta = carpeta / f"{nombre}.onnx"
    modelo.to(memory_format=torch.contiguous_format)
    exportar_onnx(modelo, ruta)
    torch.save({"cfg": cfg, "state_dict": modelo.state_dict()}, ruta.with_suffix(".pth"))
    estructura = ruta.with_suffix(".rapido.json")
    subprocess.run([sys.executable, "-B", str(RAIZ / "evaluar.py"), str(ruta),
                    "--rapido", "--json", str(estructura)], check=True)
    return {
        **json.loads(estructura.read_text(encoding="utf-8")),
        **metricas,
        "cfg": cfg,
        "nombre": nombre,
    }


def validar_int8(carpeta, candidato, xva, yva):
    ruta = carpeta / f'{candidato["nombre"]}.onnx'
    ruta_simpl = ruta.with_suffix(".simpl.onnx")
    espdl = ruta.with_suffix(".espdl")
    onnx.save(simplificar(onnx.load(str(ruta))), str(ruta_simpl))
    calibracion = list(xva[:N_CALIB].split(32))
    print(f'Cuantizando {candidato["nombre"]} y midiendo en validación', flush=True)
    try:
        with silencio():
            graph = cuantizar(ruta_simpl, espdl, calibracion, "cpu")
            acc = accuracy_ppq(graph, xva[N_CALIB:], yva[N_CALIB:].cpu(), "cpu")
    finally:
        ruta_simpl.unlink(missing_ok=True)
    candidato.update(pesos_bytes=espdl.stat().st_size, val_int8=acc)
    print(f'  Peso .espdl: {candidato["pesos_bytes"] / 1024:.1f} KB. Val int8: {acc:.2%}',
          flush=True)


def cumple_recursos(candidato, *, nivel="Bronce"):
    _, pesos_max, activ_max, macs_max, _ = next(regla for regla in NIVELES if regla[0] == nivel)
    return (candidato["pesos_bytes"] <= pesos_max
            and candidato["pico_activaciones_bytes"] <= activ_max
            and candidato["macs"] <= macs_max)


@torch.inference_mode()
def recalibrar_batchnorm(modelo, imagenes):
    """Actualiza las estadísticas acumuladas sin modificar los pesos."""
    modelo.eval()
    capas = [(capa, capa.momentum) for capa in modelo.modules()
             if isinstance(capa, torch.nn.BatchNorm2d)]
    for capa, _ in capas:
        capa.reset_running_stats()
        capa.momentum = None
        capa.train()
    try:
        for xb in imagenes.split(128):
            modelo(xb.contiguous(memory_format=torch.channels_last))
    finally:
        for capa, momentum in capas:
            capa.momentum = momentum
        modelo.eval()


def preparar_poda(modelo, cfg, anchos, train, val, dispositivo):
    """Recorta canales con L1 y mide el efecto de recalibrar BatchNorm."""
    anchos_origen = tuple(etapa[1] for etapa in cfg["stages"])
    bloques = cfg["stages"][0][2]
    if cfg != resnet_cifar(bloques, anchos_origen):
        raise ValueError("la poda de anchos requiere una ResNet CIFAR con igual profundidad por etapa")
    if any(nuevo > anterior for nuevo, anterior in zip(anchos, anchos_origen)):
        raise ValueError("los anchos de poda deben ser menores o iguales a los del checkpoint")

    modelo.to(dispositivo, memory_format=torch.channels_last)
    original = accuracy_val(modelo, *val, bs=128)
    podado, cfg_podado = transferir(modelo.cpu(), cfg, tuple(range(bloques)), tuple(anchos))
    podado.to(dispositivo, memory_format=torch.channels_last)
    tras_poda = accuracy_val(podado, *val, bs=128)
    calibracion = train[0][:8192]
    recalibrar_batchnorm(podado, calibracion)
    tras_bn = accuracy_val(podado, *val, bs=128)
    print(f"Validación float antes de podar: {original:.2%}", flush=True)
    print(f"Validación float tras podar: {tras_poda:.2%}, tras BatchNorm: {tras_bn:.2%}",
          flush=True)
    return podado, cfg_podado, {
        "anchos_origen": anchos_origen,
        "anchos_poda": anchos,
        "val_origen": original,
        "val_tras_poda": tras_poda,
        "val_tras_batchnorm": tras_bn,
        "imagenes_batchnorm": len(calibracion),
    }


def continuar(carpeta, train, val, args, dispositivo, registro, registrar):
    """Compara el checkpoint de partida y los pesos obtenidos al seguir entrenando."""
    checkpoint = torch.load(args.reanudar, map_location="cpu", weights_only=True)
    cfg = checkpoint["cfg"]
    modelo = construir(cfg)
    modelo.load_state_dict(checkpoint["state_dict"])
    xva, yva = val
    xva_cpu, yva_cpu = xva.cpu(), yva.cpu()

    if args.podar_anchos is not None:
        modelo, cfg, registro["poda"] = preparar_poda(
            modelo, cfg, args.podar_anchos, train, val, dispositivo
        )
        registrar()

    antes = accuracy_val(modelo.to(dispositivo), xva, yva, bs=128)
    inicio = guardar_candidato(carpeta, "inicio", modelo, cfg, {"val_float": antes})
    validar_int8(carpeta, inicio, xva_cpu, yva_cpu)
    registro["inicio"] = inicio
    registrar()

    print(f"Ajuste fino desde el checkpoint, con tasa de aprendizaje {args.lr_reanudar:g}",
          flush=True)
    profesor = None
    if args.destilar:
        ruta_profesor = RAIZ / "baseline_resnet56.pth"
        ck_profesor = torch.load(ruta_profesor, map_location="cpu", weights_only=True)
        # Mantiene la secuencia de lotes y aumentos del ajuste sin profesor.
        with torch.random.fork_rng(devices=[]):
            profesor = construir(ck_profesor["cfg"])
        profesor.load_state_dict(ck_profesor["state_dict"])
        profesor.to(dispositivo, memory_format=torch.channels_last).eval()
        registro["profesor"] = ruta_profesor.name
        print(f"Profesor ResNet-56, temperatura {args.temperatura:g}, alpha {args.alpha:g}",
              flush=True)
        registrar()
    metricas = ajustar(modelo, train, val, args.epocas_extra, dispositivo, lr=args.lr_reanudar,
                       profesor=profesor, temperatura=args.temperatura, alpha=args.alpha)
    candidato = guardar_candidato(carpeta, "continuacion", modelo, cfg, metricas)
    validar_int8(carpeta, candidato, xva_cpu, yva_cpu)
    registro["continuacion"] = candidato
    registrar()

    aptos = [c for c in (inicio, candidato) if cumple_recursos(c)]
    if not aptos:
        print("Los candidatos quedan fuera de los límites de recursos de Bronce.", flush=True)
        return
    mejor = max(aptos, key=lambda c: c["val_int8"])
    evaluar_final(carpeta, mejor, registro, registrar, evaluar_test=args.evaluar_test)


def evaluar_final(carpeta, mejor, registro, registrar, *, evaluar_test):
    registro["seleccionado"] = mejor["nombre"]
    registrar()
    if not evaluar_test:
        print(f'Mejor candidato en validación: {mejor["nombre"]} ({mejor["val_int8"]:.2%} int8).',
              flush=True)
        return
    if mejor["val_int8"] < ACC_MIN:
        print(f'El mejor candidato llega a {mejor["val_int8"]:.2%} int8 en validación.', flush=True)
        return

    ruta = carpeta / f'{mejor["nombre"]}.onnx'
    oficial = carpeta / "evaluacion_oficial.json"
    subprocess.run([sys.executable, "-B", str(RAIZ / "evaluar.py"), str(ruta), "--device", "cpu",
                    "--json", str(oficial)], check=True)
    registro["evaluacion_oficial"] = json.loads(oficial.read_text(encoding="utf-8"))
    if "Bronce" in registro["evaluacion_oficial"]["niveles"]:
        shutil.copyfile(ruta, carpeta / "bronce.onnx")
    registrar()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--salidas", type=Path, help="carpeta nueva para esta corrida")
    ap.add_argument("--reanudar", type=Path, help="checkpoint desde el que continuar el ajuste")
    ap.add_argument("--podar-anchos", type=int, nargs=3, metavar=("ETAPA1", "ETAPA2", "ETAPA3"),
                    help="recorta canales del checkpoint con L1 y recalibra BatchNorm")
    ap.add_argument("--lr-reanudar", type=float, default=0.003,
                    help="tasa de aprendizaje inicial para el ajuste desde el checkpoint")
    ap.add_argument("--destilar", action="store_true", help="usa la ResNet-56 provista como profesor")
    ap.add_argument("--temperatura", type=float, default=4.0)
    ap.add_argument("--alpha", type=float, default=0.5, help="peso de la pérdida de destilación")
    ap.add_argument("--epocas-ronda", type=int, default=3)
    ap.add_argument("--epocas-extra", type=int, default=20)
    ap.add_argument("--evaluar-test", action="store_true",
                    help="ejecuta la evaluación oficial después de fijar el candidato")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hilos", type=int, default=4)
    args = ap.parse_args()
    if args.epocas_ronda < 0 or args.epocas_extra < 0 or args.hilos < 1:
        ap.error("las épocas deben ser no negativas y la cantidad de hilos debe ser positiva")

    if args.reanudar is not None:
        args.reanudar = args.reanudar.resolve()
        if not args.reanudar.is_file():
            ap.error("el checkpoint indicado en --reanudar debe existir")
        if not 0 < args.lr_reanudar < float("inf"):
            ap.error("--lr-reanudar debe ser una tasa positiva y finita")

    if args.podar_anchos is not None and (args.reanudar is None or min(args.podar_anchos) < 1):
        ap.error("--podar-anchos requiere --reanudar y tres anchos positivos")

    if args.destilar and args.reanudar is None:
        ap.error("--destilar requiere un checkpoint en --reanudar")
    if args.destilar and (not 0 < args.temperatura < float("inf") or not 0 < args.alpha <= 1):
        ap.error("la temperatura debe ser positiva y finita, y alpha debe estar en (0, 1]")

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.hilos)
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    carpeta = (args.salidas or RAIZ / "salidas" / f'bronce_{datetime.now():%Y%m%d_%H%M%S}').resolve()
    carpeta.mkdir(parents=True)
    registro = {
        "args": {**vars(args), "salidas": str(carpeta),
                 "reanudar": str(args.reanudar) if args.reanudar else None},
        "dispositivo": dispositivo,
        "rondas": [],
    }
    ruta_registro = carpeta / "resultados.json"

    def registrar():
        temporal = ruta_registro.with_suffix(".tmp")
        temporal.write_text(json.dumps(registro, indent=2, ensure_ascii=False), encoding="utf-8")
        temporal.replace(ruta_registro)

    print(f"Resultados en {carpeta} ({dispositivo})", flush=True)
    d = cargar_splits()
    datos_val = d["val"]
    train = normalizar(d["train"][0].to(dispositivo)), d["train"][1].to(dispositivo)
    val = normalizar(datos_val[0].to(dispositivo)), datos_val[1].to(dispositivo)
    del d

    if args.reanudar is not None:
        continuar(carpeta, train, val, args, dispositivo, registro, registrar)
        return

    ck = torch.load(RAIZ / "baseline_resnet56.pth", map_location="cpu", weights_only=True)
    cfg = ck["cfg"]
    modelo = construir(cfg)
    modelo.load_state_dict(ck["state_dict"])
    verificar_transferencia(modelo, cfg, datos_val[0])
    print("Transferencia completa verificada contra los logits del baseline.", flush=True)
    modelo.to(dispositivo, memory_format=torch.channels_last)
    registro["baseline_val_float"] = accuracy_val(modelo, *val, bs=128)
    print(f'Baseline en validación float: {registro["baseline_val_float"]:.2%}', flush=True)
    modelo.cpu()
    registrar()

    for ronda, anchos in enumerate((ANCHOS_BASE, *ANCHOS_PODA)):
        bloques = BLOQUES_RESNET20 if ronda == 0 else tuple(range(len(BLOQUES_RESNET20)))
        nombre = f"ronda_{ronda}_" + "_".join(map(str, anchos))
        print(f"ResNet-20 con anchos {anchos}", flush=True)
        modelo, cfg = transferir(modelo, cfg, bloques, anchos)
        metricas = ajustar(modelo, train, val, args.epocas_ronda, dispositivo)
        registro["rondas"].append(guardar_candidato(carpeta, nombre, modelo, cfg, metricas))
        registrar()

    finales = registro["rondas"][-2:]
    xva_cpu, yva_cpu = val[0].cpu(), val[1].cpu()
    for candidato in finales:
        validar_int8(carpeta, candidato, xva_cpu, yva_cpu)
        registrar()

    aptos = [c for c in finales if cumple_recursos(c)]
    if not aptos:
        print("Los candidatos quedan fuera de los límites de recursos de Bronce.", flush=True)
        return

    mejor = max(aptos, key=lambda c: (c["val_int8"], -c["macs"]))
    if mejor["val_int8"] < ACC_OBJETIVO_VAL and args.epocas_extra:
        cfg = mejor["cfg"]
        modelo = construir(cfg)
        checkpoint = torch.load(carpeta / f'{mejor["nombre"]}.pth',
                                map_location="cpu", weights_only=True)
        modelo.load_state_dict(checkpoint["state_dict"])
        print(f'Ajuste fino adicional para {mejor["nombre"]}', flush=True)
        metricas = ajustar(modelo, train, val, args.epocas_extra, dispositivo)
        extra = guardar_candidato(carpeta, f'{mejor["nombre"]}_extra', modelo, cfg, metricas)
        validar_int8(carpeta, extra, xva_cpu, yva_cpu)
        registro["ajuste_extra"] = extra
        if cumple_recursos(extra) and extra["val_int8"] >= mejor["val_int8"]:
            mejor = extra

    evaluar_final(carpeta, mejor, registro, registrar, evaluar_test=args.evaluar_test)


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit(subprocess.call([sys.executable, "-B", str(Path(__file__).resolve()), *sys.argv[1:]],
                                 env={**os.environ, "PYTHONHASHSEED": "0"}))
    main()

