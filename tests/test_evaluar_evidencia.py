from __future__ import annotations

import json

from scripts.evaluar_evidencia import CASOS, evaluar, resumir_juicios


def test_lote_reservado_y_recuento_de_falsos_respaldos(entorno):
    lote = json.loads(CASOS.read_text("utf-8"))
    informe, filas = evaluar(lote)
    casos = {r["caso"]: r for r in informe["casos"]}
    assert informe["modo"] == "simulado" and informe["controles_fallidos"] == 0
    assert len(casos) == 6
    assert casos["id_exacto"]["controles"]["recuperacion"]
    assert casos["parafrasis"]["controles"]["recuperacion"]
    assert casos["sin_sustento"]["hallazgos_visibles"] == 0
    assert casos["negativa"]["controles"]["negativa"]
    assert casos["enmascaramiento"]["controles"]["enmascaramiento_en_modelo_simulado"]

    pendiente = resumir_juicios(filas)
    assert pendiente["pendientes"] == 4 and pendiente["falsos_respaldos"] is None
    control, = [fila for fila in filas if fila["caso"] == "cita_irrelevante"]
    assert casos["cita_irrelevante"]["controles"]["trazabilidad"]
    assert control["cita"] == "POL-04.2" and "revocar tokens" in control["extracto"]

    # Juicios de prueba para comprobar el recuento, sin evaluar un modelo real.
    control["juicio"] = "irrelevante"
    filas[0]["juicio"] = "respalda"
    resumen = resumir_juicios(filas)
    assert resumen["pertinencia"] == {"respaldan": 1, "irrelevantes": 1, "insuficientes": 0}
    assert resumen["falsos_respaldos"] == 1 and resumen["pendientes"] == 2
