# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import html
import re


def verified_fragments(quote: str, source: str) -> list[str]:
    """Recover original source spans for accepted whitespace/HTML-equivalent anchors."""
    if quote in source:
        return [quote]

    def normalized(text: str) -> tuple[str, list[tuple[int, int]]]:
        characters = []
        positions = []
        for token in re.finditer(r"</?[A-Za-z][^>]*>|&(?:#[xX][0-9A-Fa-f]+|#\d+|\w+);|.", text, re.DOTALL):
            value = token.group()
            if value.startswith("<") and re.fullmatch(r"</?[A-Za-z][^>]*>", value):
                continue
            for character in html.unescape(value):
                character = " " if character.isspace() else character
                if character == " " and (not characters or characters[-1] == " "):
                    continue
                characters.append(character)
                positions.append(token.span())
        if characters and characters[-1] == " ":
            characters.pop()
            positions.pop()
        return "".join(characters), positions

    needle, _ = normalized(quote)
    haystack, positions = normalized(source)
    start = haystack.find(needle) if needle else -1
    if start >= 0:
        left, right = positions[start][0], positions[start + len(needle) - 1][1]
        closing = re.match(r"(?:</[A-Za-z][^>]*>)+", source[right:])
        return [source[left : right + (closing.end() if closing else 0)]]
    # The gate also accepts reordered unchanged table rows. Export each matching
    # original row independently rather than claiming a fabricated contiguous quote.
    lines = [line for line in quote.splitlines() if line.strip()]
    if not lines or any("|" not in line for line in lines):
        return []
    from jobs.agro_synth.revisions.heuristics_v2 import anchors_valid

    source_rows = [line for line in source.splitlines() if line.strip().startswith("|")]
    result = []
    for line in lines:
        match = next(
            (
                row
                for row in source_rows
                if anchors_valid(
                    [{"chunk_id": "row", "quote": line}],
                    {"chunks": [{"chunk_id": "row", "role": "primary", "text": row}]},
                )
            ),
            None,
        )
        if match is None:
            return []
        result.append(match)
    return result
