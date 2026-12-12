# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import re
import unicodedata
from datetime import datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation, localcontext
from typing import Any

from jobs.agro_synth.policy import canonical, digest

# Source column identities are retained alongside readable labels. These labels
# are a rendering map, never a unit conversion or an inferred scientific claim.
LABELS = {
    "NR_REGISTRO": "Número do registro",
    "MARCA_COMERCIAL": "Marca comercial",
    "FORMULACAO": "Formulação",
    "INGREDIENTE_ATIVO": "Ingrediente ativo",
    "CULTURA": "Cultura",
    "PRAGA_NOME_CIENTIFICO": "Praga — nome científico",
    "PRAGA_NOME_COMUM": "Praga — nome comum",
    "CLASSE_TOXICOLOGICA": "Classe toxicológica",
    "CLASSE_AMBIENTAL": "Classe ambiental",
    "MODO_DE_ACAO": "Modo de ação",
    "SITUACAO": "Situação",
    "ORGANICOS": "Orgânicos",
    "NM_SEGURADO": "Nome do segurado",
    "NR_DOCUMENTO_SEGURADO": "Documento do segurado",
    "NM_CULTURA_GLOBAL": "Cultura ou atividade segurada",
    "NR_AREA_TOTAL": "Área total segurada",
    "NM_MUNICIPIO_PROPRIEDADE": "Município da propriedade",
    "SG_UF_PROPRIEDADE": "UF da propriedade",
    "VL_LIMITE_GARANTIA": "Valor segurado",
    "VL_PREMIO_LIQUIDO": "Prêmio líquido",
    "VL_SUBVENCAO_FEDERAL": "Subvenção federal",
    "CLASS_ID": "Código da classe",
    "CLASS_LEVEL_1": "Classe — nível 1",
    "CLASS_LEVEL_2": "Classe — nível 2",
    "CLASS_LEVEL_3": "Classe — nível 3",
    "ID": "Identificador",
    "GEOCODIGO": "Geocódigo",
    "municipio": "Município",
    "area_ha": "Área total (ha)",
    "qt_imv": "Quantidade de imóveis",
    "a_rl": "Reserva Legal",
    "rlrecompor": "Reserva Legal a recompor",
    "period": "Período",
    "variable": "Variável",
    "unit": "Unidade",
    "value": "Valor",
    "locality": "Localidade",
    "classifications": "Classificações",
    "value_type": "Tipo do valor",
    "measurement_header": "Cabeçalho da medição",
    "station_code": "Código da estação",
    "reference_period": "Período de referência",
    "produto": "Produto",
    "uf": "UF",
    "ano": "Ano",
    "mes": "Mês",
    "valor_produto_kg": "Preço informado (valor_produto_kg)",
    "dsc_nivel_comercializacao": "Nível de comercialização",
    "nom_municipio": "Município",
    "cod_ibge": "Código IBGE",
    "semana": "Semana",
}
IDENTIFIER = re.compile(
    r"(?:^|_)(?:id|cd|cod|codigo|geocodigo|geocode|code|registro|apolice|proposta|documento|cpf|cnpj|cep|processo|ano|anomes|mes|year|month|day|period|snapshot|data|date|timestamp)(?:_|$)",
    re.I,
)
NUMERIC = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\Z")


def normalized_key(key: str) -> str:
    ascii_key = "".join(c for c in unicodedata.normalize("NFKD", key) if not unicodedata.combining(c))
    ascii_key = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", ascii_key)
    ascii_key = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", ascii_key)
    return re.sub(r"[^a-zA-Z0-9]+", "_", ascii_key).casefold()


def format_number(value: Any, places: int | None = None) -> str:
    """Exact decimal rendering; quantize only an explicitly requested final result."""
    with localcontext() as context:
        context.prec = max(80, len(str(value)) * 2)
        number = Decimal(str(value))
        if not number.is_finite():
            raise ValueError("Non-finite quantity")
        if places is not None:
            if not 0 <= places <= 20:
                raise ValueError("Invalid final-result precision")
            number = number.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
        text = format(number, "f")
    sign = "-" if text.startswith("-") else ""
    text = text.lstrip("-")
    whole, dot, fraction = text.partition(".")
    grouped = f"{int(whole):,}".replace(",", ".")
    return sign + grouped + ("," + fraction if dot else "")


def cell_text(value: Any, key: str = "", *, dates1904: bool | None = None) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, dict):
        if "source_value" in value and "headers" in value:
            header = " / ".join(str(v) for v in value["headers"])
            field = "code" if re.search(r"código|codigo|^n[º°]$", header, re.I) else key
            if value.get("storage") == "Excel date serial" and value["source_value"] is not None:
                rendered = (
                    str(value["source_value"])
                    if dates1904 is None
                    else cell_text(value["source_value"], "DT_source", dates1904=dates1904)
                )
            else:
                rendered = cell_text(value["source_value"], field, dates1904=dates1904)
            return (
                header
                + ": "
                + rendered
                + (" (armazenamento: " + str(value["storage"]) + ")" if value.get("storage") else "")
            )
        if ("nome" in value or "name" in value) and set(value) <= {"nome", "name", "id", "code"}:
            name = str(value.get("nome", value.get("name")))
            code = value.get("id", value.get("code"))
            return name + (f" (código {code})" if code is not None else "")
        return "; ".join(f"{label(k)}: {cell_text(v, k, dates1904=dates1904)}" for k, v in value.items())
    if isinstance(value, list):
        return "; ".join(cell_text(v, key, dates1904=dates1904) for v in value)
    text = str(value)
    identity = normalized_key(key)
    if identity.startswith("dt_") and dates1904 is not None and NUMERIC.fullmatch(text):
        number = Decimal(text)
        if number >= 61 or dates1904:
            base = datetime(1904, 1, 1) if dates1904 else datetime(1899, 12, 30)
            return (
                (base + timedelta(days=float(number))).isoformat(sep=" ", timespec="seconds").removesuffix(" 00:00:00")
            )
    if not IDENTIFIER.search(identity) and not re.match(r"^0\d", text) and NUMERIC.fullmatch(text):
        try:
            return format_number(text)
        except InvalidOperation:
            pass
    return text


def label(key: str) -> str:
    if re.fullmatch(r"y\d{4}", key):
        return key[1:]
    return LABELS.get(key, key.replace("_", " "))


def parse_panel(text: str) -> dict:
    """Recover all factored source fields, typed cells, row contexts and multiplicity."""
    sections: dict[str, list[str]] = {}
    current = ""
    for line in text.splitlines():
        if line.startswith("## "):
            current = line[3:]
            sections.setdefault(current, [])
        else:
            sections.setdefault(current, []).append(line)

    def object_section(name: str) -> dict:
        lines = [line for line in sections.get(name, []) if line.strip()]
        return json.loads(lines[0]) if lines else {}

    shared = object_section("Contexto compartilhado")
    constants = object_section("Campos constantes")
    contexts = {}
    for line in sections.get("Contextos das linhas", []):
        if line.strip():
            key, value = line.split(": ", 1)
            contexts[key] = json.loads(value)
    lines = [line for line in sections.get("Observações", []) if line.startswith("|")]
    if len(lines) < 2:
        raise ValueError("Missing structured observation table")
    headers = [v.strip() for v in lines[0].strip("|").split("|")]
    rows, row_contexts = [], []
    for line in lines[2:]:
        cells = [v.strip() for v in line.strip("|").split("|")]
        if len(cells) != len(headers):
            raise ValueError("Structured table width mismatch")
        record = dict(constants)
        context = dict(shared)
        for key, value in zip(headers, cells):
            if key == "contexto":
                if value not in contexts:
                    raise ValueError("Missing row-context identity")
                context.update(contexts[value])
            elif value != "∅" and key != "_observation":
                record[key] = json.loads(value)
        rows.append(record)
        row_contexts.append(context)
    return {"shared": shared, "constants": constants, "records": rows, "contexts": row_contexts}


def render_typed_panel(panel: dict, title: str) -> str:
    """Repack transformed records into the same lossless JSON-cell Markdown format."""
    rows = panel["records"]
    keys = list(dict.fromkeys(key for row in rows for key in row))
    constants = {
        key: rows[0][key]
        for key in keys
        if key in rows[0] and all(key in row and row[key] == rows[0][key] for row in rows)
    }
    varied = [key for key in keys if key not in constants]
    shared = panel["shared"]
    contexts = [
        {key: value for key, value in context.items() if key not in shared or value != shared[key]}
        for context in panel["contexts"]
    ]
    unique = {canonical(context): context for context in contexts}
    identifiers = {key: f"C{n}" for n, key in enumerate(unique, 1)}
    annotated = any(contexts)
    lines = ["# " + title]
    if shared:
        lines += ["\n## Contexto compartilhado", canonical(shared)]
    if constants:
        lines += ["\n## Campos constantes", canonical(constants)]
    if annotated:
        lines += ["\n## Contextos das linhas"]
        lines += [identifiers[key] + ": " + canonical(context) for key, context in unique.items()]
    headers = (["contexto"] if annotated else []) + (varied or ["_observation"])
    lines += ["\n## Observações", "| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for number, (row, context) in enumerate(zip(rows, contexts), 1):
        cells = [identifiers[canonical(context)]] if annotated else []
        cells += (
            [canonical(row[key]).replace("|", "\\u007c") if key in row else "∅" for key in varied]
            if varied
            else [str(number)]
        )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def definitions(panel: dict, authority: str) -> list[dict]:
    result = {}
    for context in panel["contexts"]:
        for field, definition in context.get("fields", {}).items():
            if not isinstance(definition, dict) or not (
                definition.get("description") or definition.get("descriptions") or definition.get("unit")
            ):
                continue
            identity = {"authority": authority, "field": field, "definition": definition}
            result[digest(identity)] = {"concept_id": digest(identity), **identity}
    return list(result.values())


def render_panel(
    panel: dict,
    title: str,
    *,
    include_definitions: bool = True,
    exclude_fields: set[str] | None = None,
) -> str:
    """One table, shared facts once, and conventional scoped notes for differing rows."""
    exclude_fields = exclude_fields or set()
    parts = ["# " + title]
    shared = panel.get("shared", {})
    shared_notes = {k: v for k, v in shared.items() if k != "fields" and v not in ({}, [])}
    if shared_notes:
        parts.extend(f"- {label(k)}: {cell_text(v, k)}" for k, v in shared_notes.items())
    epoch = shared.get("spreadsheet_dates", {}).get("date1904")
    rows = [{k: v for k, v in record.items() if k not in exclude_fields} for record in panel["records"]]
    keys = list(dict.fromkeys(k for record in rows for k in record))
    constants = {k: rows[0][k] for k in keys if k in rows[0] and all(k in r and r[k] == rows[0][k] for r in rows)}
    varied = [k for k in keys if k not in constants]
    if constants:
        parts.append("\n## Valores comuns às observações")
        parts.extend(f"- {label(k)}: {cell_text(v, k, dates1904=epoch)}" for k, v in constants.items())
    contexts: dict[str, int] = {}
    notes = []
    row_notes = []
    for context in panel["contexts"]:
        extra = {k: v for k, v in context.items() if k != "fields" and (k not in shared or v != shared[k])}
        if include_definitions and context.get("fields") != shared.get("fields") and context.get("fields"):
            extra["fields"] = context["fields"]
        if not extra:
            row_notes.append("")
            continue
        key = canonical(extra)
        if key not in contexts:
            contexts[key] = len(notes) + 1
            notes.append(extra)
        row_notes.append("Nota " + str(contexts[key]))
    annotated = any(row_notes)

    def escape(value: str) -> str:
        return value.replace("|", "&#124;").replace("\n", "<br>")

    if varied or annotated:
        headers = [label(k) for k in varied] + (["Notas aplicáveis à linha"] if annotated else [])
        parts.append("\n## Observações")
        parts.append("| " + " | ".join(escape(v) for v in headers) + " |")
        parts.append("| " + " | ".join("---" for _ in headers) + " |")
        for record, context, note in zip(rows, panel["contexts"], row_notes):
            local_epoch = context.get("spreadsheet_dates", {}).get("date1904", epoch)
            values = [escape(cell_text(record[k], k, dates1904=local_epoch)) if k in record else "∅" for k in varied]
            if annotated:
                values.append(note)
            parts.append("| " + " | ".join(values) + " |")
    else:
        parts.append(f"Número de observações com esses valores: {len(rows)}")
    if include_definitions and shared.get("fields"):
        parts.append("\n## Definições das colunas")
        parts.extend(f"- {label(k)}: {cell_text(v, k)}" for k, v in shared["fields"].items())
    for number, note in enumerate(notes, 1):
        parts.append(f"\n### Nota {number}")
        parts.extend(f"- {label(k)}: {cell_text(v, k)}" for k, v in note.items())
    return "\n".join(parts)
