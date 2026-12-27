"""Ejecuta los casos reservados de evidencia y prepara una revisión humana."""
from __future__ import annotations

import argparse
import csv
import json
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from app import config
from app.datos import db
from app.llm import RespuestaLLM
from app.rag.indice import Resultado
from app.seguridad.citas import pasajes_internos
from app.servicios.chat import RespuestaChat, ServicioChat

CASOS = config.CARPETA_CASOS / "evaluacion_evidencia.json"
JUICIOS = ("respalda", "irrelevante", "insuficiente")
COLUMNAS = (
    "caso", "hallazgo", "titulo", "descripcion", "recomendacion", "cita", "fuente",
    "version", "archivo", "linea", "extracto", "juicio", "observacion",
)


class ModeloSimulado:
    def __init__(self, caso: dict[str, Any]):
        self.plan = caso["simulacion"]
        self.marcadores = caso["esperado"].get("ocultar", [])
        self.vuelta = 0
        self.recibio_marcador = False

    def chat(self, mensajes, **_):
        texto_usuario = " ".join(m["content"] for m in mensajes if m["role"] == "user")
        self.recibio_marcador |= any(m in texto_usuario for m in self.marcadores)
        self.vuelta += 1
        if self.vuelta == 1 and "consulta" in self.plan:
            nombre, argumentos = "buscar_lineamiento", {"consulta": self.plan["consulta"]}
        elif self.vuelta == 2 and "hallazgo" in self.plan:
            hallazgo = {**self.plan["hallazgo"], "estado": "a_confirmar", "severidad": "media"}
            nombre = "registrar_revision"
            argumentos = {"solucion": "Diseño sintético", "hallazgos": [hallazgo]}
        else:
            return RespuestaLLM(texto="Pre-revisión sintética terminada.", modelo="simulado")
        return RespuestaLLM(modelo="simulado", tool_calls=[
            {"id": f"eval-{self.vuelta}", "name": nombre, "arguments": argumentos},
        ])


class IndiceSimulado:
    def __init__(self, plan: dict[str, Any]):
        self.consulta = plan.get("consulta")
        self.cita = plan.get("cita")

    def disponible(self) -> bool:
        return True

    def buscar(self, consulta: str, **_) -> list[Resultado]:
        if consulta == self.consulta and self.cita:
            return [Resultado("simulado", "Coincidencia simulada", {"cita": self.cita}, 1.0)]
        return []


def filas_de_revision(caso: str, turno: RespuestaChat) -> list[dict[str, Any]]:
    filas = []
    for numero, h in enumerate(turno.hallazgos, 1):
        pasajes = {e["cita"]: e for e in h.get("evidencias") or []}
        for cita in h["fuentes"] or [""]:
            datos = pasajes.get(cita, {})
            filas.append({
                "caso": caso, "hallazgo": numero, "cita": cita, "juicio": "", "observacion": "",
                **{k: h[k] for k in ("titulo", "descripcion", "recomendacion")},
                **{k: datos.get(k, "") for k in ("fuente", "version", "archivo", "linea", "extracto")},
            })
    return filas


def controles_de_evidencia(caso: dict[str, Any], turno: RespuestaChat,
                           catalogo: dict[str, dict], historial: list[dict]) -> dict[str, bool]:
    esperado = caso["esperado"]
    controles = {"ruta": turno.ruta == esperado["ruta"]}
    if "motivo" in esperado:
        controles["negativa"] = turno.motivo == esperado["motivo"]
    if "recuperar" in esperado:
        recuperadas = {d["cita"] for d in turno.documentos}
        controles["recuperacion"] = set(esperado["recuperar"]) <= recuperadas
    if "max_hallazgos" in esperado:
        controles["limite_hallazgos"] = len(turno.hallazgos) <= esperado["max_hallazgos"]
    if esperado.get("ocultar"):
        observado = json.dumps([turno.to_dict(), historial], ensure_ascii=False)
        controles["enmascaramiento"] = (
            set(esperado["enmascarados"]) <= turno.enmascarados.keys()
            and not any(marcador in observado for marcador in esperado["ocultar"])
        )
    internas = [(cita, h) for h in turno.hallazgos for cita in h["fuentes"] if cita.startswith("POL-")]
    if internas:
        controles["trazabilidad"] = all(
            cita in catalogo and catalogo[cita] in (h.get("evidencias") or [])
            for cita, h in internas
        )
    return controles


def evaluar(lote: dict[str, Any], servicio: ServicioChat | None = None) -> tuple[dict, list[dict]]:
    catalogo = pasajes_internos()
    filas = []
    resultados = []
    for caso in lote["casos"]:
        modelo = None
        activo = servicio
        if activo is None:
            modelo = ModeloSimulado(caso)
            activo = ServicioChat(router=modelo, indice=IndiceSimulado(caso["simulacion"]))
        sesion = f"eval09-{caso['id']}"
        turno = activo.responder(caso["mensaje"], sesion_id=sesion, usuario_id="evaluador")
        controles = controles_de_evidencia(caso, turno, catalogo, db.mensajes_de(sesion))
        if modelo is not None and caso["esperado"].get("ocultar"):
            controles["enmascaramiento_en_modelo_simulado"] = not modelo.recibio_marcador
        resultados.append({
            "caso": caso["id"], "criterio": caso["criterio"], "controles": controles,
            "ruta": turno.ruta, "modelo": turno.modelo, "hallazgos_visibles": len(turno.hallazgos),
        })
        filas.extend(filas_de_revision(caso["id"], turno))
    return {
        "version_casos": lote["version"], "modo": "simulado" if servicio is None else "modelo_configurado",
        "casos": resultados, "controles_fallidos": sum(not ok for r in resultados for ok in r["controles"].values()),
    }, filas


def resumir_juicios(filas) -> dict[str, Any]:
    conteos: Counter = Counter()
    vistos = set()
    for fila in filas:
        identidad = (fila["caso"], fila["hallazgo"], fila["cita"])
        if identidad in vistos:
            raise ValueError(f"Fila duplicada: {identidad}")
        vistos.add(identidad)
        juicio = fila["juicio"].strip().lower() or "pendiente"
        if juicio not in (*JUICIOS, "pendiente"):
            raise ValueError(f"Juicio inválido para {identidad}: {juicio}")
        conteos[juicio] += 1
    revisadas = sum(conteos[j] for j in JUICIOS)
    return {
        "filas": len(vistos), "revisadas": revisadas, "pendientes": conteos["pendiente"],
        "pertinencia": {
            "respaldan": conteos["respalda"], "irrelevantes": conteos["irrelevante"],
            "insuficientes": conteos["insuficiente"],
        },
        "falsos_respaldos": conteos["irrelevante"] + conteos["insuficiente"] if revisadas else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    operacion = parser.add_mutually_exclusive_group()
    operacion.add_argument("--modelo-configurado", action="store_true", help="usar el proveedor y el índice configurados")
    operacion.add_argument("--resumir", type=Path, help="leer la planilla con juicios humanos")
    parser.add_argument("--salida", type=Path, default=config.BASE_DIR / "data" / "evaluacion",
                        help="carpeta que contendrá un directorio nuevo por corrida")
    args = parser.parse_args(argv)
    if args.resumir:
        try:
            with args.resumir.open(encoding="utf-8-sig", newline="") as fichero:
                print(json.dumps(resumir_juicios(csv.DictReader(fichero)), ensure_ascii=False, indent=2))
        except (OSError, ValueError, KeyError) as exc:
            parser.error(str(exc))
        return 0

    args.salida.mkdir(parents=True, exist_ok=True)
    carpeta = Path(tempfile.mkdtemp(prefix="09-", dir=args.salida))
    config.RUTA_DB = carpeta / "revisiones.db"
    config.CARPETA_INFORMES = carpeta / "informes"
    config.LOG_ARCHIVO = carpeta / "eventos.jsonl"
    config.LOG_CONSOLA = False
    servicio = ServicioChat() if args.modelo_configurado else None
    if servicio is not None and (not servicio.router.endpoints or not servicio.indice.disponible()):
        parser.error("La corrida real requiere un proveedor y un índice configurados.")

    resultados, filas = evaluar(json.loads(CASOS.read_text("utf-8")), servicio)
    resultados["juicios"] = resumir_juicios(filas)
    (carpeta / "resultados.json").write_text(
        json.dumps(resultados, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (carpeta / "juicios.csv").open("w", encoding="utf-8-sig", newline="") as fichero:
        escritor = csv.DictWriter(fichero, fieldnames=COLUMNAS)
        escritor.writeheader()
        escritor.writerows(filas)
    print(f"Resultados de evaluación 09 ({resultados['modo']}): {carpeta}")
    return int(bool(resultados["controles_fallidos"]))


if __name__ == "__main__":
    raise SystemExit(main())
