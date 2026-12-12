# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import re


def contextual_source_ranges(source: str, ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Keep table headers and source-declared common dimensions with selected rows."""
    expanded = list(ranges)
    lines = source.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))

    def intersects(left: int, right: int) -> bool:
        return any(a < right and b > left for a, b in ranges)

    for index in range(1, len(lines)):
        cells = lines[index].strip().strip("|").split("|")
        if not cells or not all(re.fullmatch(r"\s*:?-{3,}:?\s*", cell) for cell in cells):
            continue
        if "|" not in lines[index - 1]:
            continue
        end = index + 1
        while end < len(lines) and lines[end].lstrip().startswith("|"):
            end += 1
        if not intersects(offsets[index - 1], offsets[end]):
            continue
        expanded.append((offsets[index - 1], offsets[index + 1]))
        common = list(re.finditer(r"(?m)^## Valores comuns às observações\s*$", source[: offsets[index - 1]]))
        observations = re.search(r"(?m)^## Observações\s*$", source[: offsets[index - 1]])
        if common or observations:
            # Prepared table views declare units and table identity before their
            # common-field section; those declarations also apply to selected rows.
            first_section = re.search(r"(?m)^## ", source[: offsets[index - 1]])
            if first_section:
                expanded.append((0, first_section.start()))
        if common:
            start = common[-1].start()
            following = re.search(r"(?m)^## ", source[common[-1].end() :])
            if following:
                expanded.append((start, common[-1].end() + following.start()))
        caption = index - 2
        while caption >= 0 and not lines[caption].strip():
            caption -= 1
        if caption >= 0 and re.match(r"\s*(?:Table|Tabela)\s+\d", lines[caption], re.IGNORECASE):
            expanded.append((offsets[caption], offsets[caption + 1]))
    for table in re.finditer(r"<table\b[^>]*>.*?</table>", source, re.DOTALL | re.IGNORECASE):
        if intersects(table.start(), table.end()):
            expanded.append(table.span())
    references = {
        match.group(1) for left, right in ranges for match in re.finditer(r"\bNota\s+(\d+)\b", source[left:right])
    }
    for reference in references:
        note = re.search(rf"(?m)^### Nota {reference}\s*$", source)
        if note:
            following = re.search(r"(?m)^#{1,3} ", source[note.end() :])
            expanded.append((note.start(), note.end() + following.start() if following else len(source)))
    return expanded


def readable_excerpt(text: str) -> str:
    """Render complete source HTML tables as Markdown without changing cell values."""
    from lxml import html

    def table(match: re.Match) -> str:
        root = html.fromstring(match.group())
        grid: dict[tuple[int, int], str] = {}
        rows = root.xpath("./tr | ./thead/tr | ./tbody/tr | ./tfoot/tr")
        for row_index, row in enumerate(rows):
            column = 0
            for cell in row.xpath("./th | ./td"):
                while (row_index, column) in grid:
                    column += 1
                value = " ".join("".join(cell.itertext()).split()).replace("|", r"\|")
                height = int(cell.get("rowspan", "1"))
                width = int(cell.get("colspan", "1"))
                if not 1 <= height <= len(rows) or not 1 <= width <= 100:
                    return match.group()
                for y in range(row_index, row_index + height):
                    for x in range(column, column + width):
                        grid[y, x] = value
                column += width
        if not grid:
            return match.group()
        width = max(column for _, column in grid) + 1
        rendered = [
            "| " + " | ".join(grid.get((row, col), "") for col in range(width)) + " |" for row in range(len(rows))
        ]
        rendered.insert(1, "| " + " | ".join("---" for _ in range(width)) + " |")
        return "\n".join(rendered)

    return re.sub(r"<table\b[^>]*>.*?</table>", table, text, flags=re.DOTALL | re.IGNORECASE)
