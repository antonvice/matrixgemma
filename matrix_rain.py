#!/usr/bin/env python3
"""Matrix-style terminal reveal for DiffusionGemma output.

This is a visual layer that works on macOS terminals today. It does not claim to
modify llama.cpp logits unless your backend exposes per-step logits.
"""

from __future__ import annotations

import argparse
import os
import random
import shlex
import shutil
import subprocess
import sys
import textwrap
import time
from dataclasses import dataclass


MATRIX_GLYPHS = (
    "ｱｲｳｴｵｶｷｸｹｺｻｼｽｾｿﾀﾁﾂﾃﾄﾅﾆﾇﾈﾉ"
    "ﾊﾋﾌﾍﾎﾏﾐﾑﾒﾓﾔﾕﾖﾗﾘﾙﾚﾛﾜｦﾝ"
    "0123456789+-*/=<>{}[]()#$%&"
)


@dataclass(frozen=True)
class Palette:
    dim: str = "\033[2;32m"
    bright: str = "\033[92m"
    white: str = "\033[97m"
    reset: str = "\033[0m"
    clear: str = "\033[2J\033[H"
    hide_cursor: str = "\033[?25l"
    show_cursor: str = "\033[?25h"


def terminal_width(default: int = 88) -> int:
    return shutil.get_terminal_size((default, 24)).columns


def clean_text(text: str) -> str:
    lines = [line.rstrip() for line in text.strip().splitlines()]
    return "\n".join(line for line in lines if line)


def run_command(command: str, prompt: str, timeout: int) -> str:
    rendered = command.format(prompt=shlex.quote(prompt), prompt_raw=prompt)
    result = subprocess.run(
        rendered,
        shell=True,
        check=False,
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    output = clean_text(result.stdout)
    if result.returncode != 0 and not output:
        raise RuntimeError(result.stderr.strip() or f"command failed: {rendered}")
    return output or clean_text(result.stderr)


def wrap_to_canvas(text: str, width: int) -> list[str]:
    wrapped: list[str] = []
    for paragraph in text.splitlines():
        if not paragraph:
            wrapped.append("")
            continue
        wrapped.extend(textwrap.wrap(paragraph, width=width, replace_whitespace=False))
    return wrapped or [""]


def random_canvas(rows: int, width: int) -> list[list[str]]:
    return [[random.choice(MATRIX_GLYPHS) for _ in range(width)] for _ in range(rows)]


def reveal_frame(
    target_lines: list[str],
    canvas: list[list[str]],
    step: int,
    steps: int,
    palette: Palette,
) -> str:
    alpha = min(1.0, max(0.0, step / max(1, steps - 1)))
    sharpened = alpha * alpha * (3 - 2 * alpha)
    rows = len(canvas)
    width = len(canvas[0]) if canvas else 0
    output = [palette.clear]

    for row in range(rows):
        target = target_lines[row] if row < len(target_lines) else ""
        chars: list[str] = []
        for col in range(width):
            wanted = target[col] if col < len(target) else " "
            reveal_threshold = (col / max(1, width)) * 0.18
            locked = sharpened > random.random() * (1.0 - reveal_threshold)

            if wanted == " " and sharpened > 0.72:
                chars.append(" ")
            elif locked:
                color = palette.white if step >= steps - 2 else palette.bright
                chars.append(f"{color}{wanted}{palette.reset}")
            else:
                if random.random() < 0.38:
                    canvas[row][col] = random.choice(MATRIX_GLYPHS)
                color = palette.bright if random.random() < 0.12 else palette.dim
                chars.append(f"{color}{canvas[row][col]}{palette.reset}")
        output.append("".join(chars).rstrip())

    return "\n".join(output)


def animate(text: str, width: int, steps: int, delay: float, no_color: bool) -> None:
    palette = Palette()
    if no_color or not sys.stdout.isatty():
        palette = Palette(dim="", bright="", white="", reset="", clear="\n", hide_cursor="", show_cursor="")

    target_lines = wrap_to_canvas(clean_text(text), width)
    rows = min(max(len(target_lines), 5), shutil.get_terminal_size((width, 28)).lines - 2)
    target_lines = target_lines[:rows]
    canvas = random_canvas(rows, width)

    sys.stdout.write(palette.hide_cursor)
    try:
        for step in range(steps):
            sys.stdout.write(reveal_frame(target_lines, canvas, step, steps, palette))
            sys.stdout.write("\n")
            sys.stdout.flush()
            time.sleep(delay)
        sys.stdout.write(palette.clear)
        sys.stdout.write("\n".join(target_lines))
        sys.stdout.write("\n")
        sys.stdout.flush()
    finally:
        sys.stdout.write(palette.show_cursor)
        sys.stdout.flush()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render Matrix rain that resolves into model output.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Text to reveal.")
    source.add_argument("--file", help="File containing text to reveal.")
    source.add_argument("--command", help='Command to run. Use "{prompt}" where the prompt should go.')
    parser.add_argument("--prompt", default="", help="Prompt inserted into --command.")
    parser.add_argument("--timeout", type=int, default=600, help="Command timeout in seconds.")
    parser.add_argument("--width", type=int, default=min(terminal_width(), 96), help="Canvas width.")
    parser.add_argument("--steps", type=int, default=30, help="Animation steps.")
    parser.add_argument("--delay", type=float, default=0.055, help="Delay between frames.")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI colors.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.text is not None:
        text = args.text
    elif args.file is not None:
        with open(args.file, "r", encoding="utf-8") as handle:
            text = handle.read()
    else:
        text = run_command(args.command, args.prompt, args.timeout)

    width = max(24, args.width)
    animate(text=text, width=width, steps=max(2, args.steps), delay=max(0.0, args.delay), no_color=args.no_color)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
