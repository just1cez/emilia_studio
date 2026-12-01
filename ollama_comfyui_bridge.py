#!/usr/bin/env python3
"""Translate a Chinese idea with Ollama and render it through ``emilia idea``."""

from __future__ import annotations

import argparse
import sys

from emilia_studio.cli import main as emilia_main
from emilia_studio.compiler import BridgeError
from emilia_studio.config import EMILIA_ANGLE_SPECS, EMILIA_MAGIC_TAGS, EMILIA_OUTFIT_MODES


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="用 Ollama 把中文想法改写成提示词，并通过 Emilia Studio 2 阶段高画质管线渲染。"
    )
    parser.add_argument("idea", nargs="+", help="中文生图想法")
    parser.add_argument("--seed", type=int, default=None, help="指定随机种子")
    parser.add_argument("--pag", action="store_true", help="启用 PAG scale 0.8")
    parser.add_argument("--auto-gate", action="store_true", help="启用自动瞳色修复与结构质检门禁")
    parser.add_argument("--steps", type=int, choices=range(1, 101), metavar="N", help="覆盖 Stage 1 Pass 1 采样步数")
    parser.add_argument(
        "--style",
        choices=("anime", "illustration", "cinematic"),
        default="anime",
        help="生成风格提示，默认为日系动画原画风格",
    )
    parser.add_argument("--outfit", choices=tuple(EMILIA_OUTFIT_MODES), default=None, help="爱蜜莉雅服装模式")
    parser.add_argument("--angle", choices=tuple(EMILIA_ANGLE_SPECS), default=None, help="镜头视角与姿态参考路由")
    parser.add_argument("--puck", action="store_true", help="加入帕克猫精灵同行")
    parser.add_argument("--magic", choices=tuple(EMILIA_MAGIC_TAGS), default=None, help="冰魔法粒子光效")
    parser.add_argument(
        "--guidance-interval",
        type=float,
        nargs="?",
        const=0.35,
        default=None,
        metavar="SIGMA",
        help="Stage 1 在 sigma <= SIGMA (默认 0.35) 后只算正向条件、跳过 CFG，采样约快 1.3 倍",
    )
    return parser.parse_args(argv)


def _idea_command(args: argparse.Namespace, idea: str) -> list[str]:
    """The equivalent ``emilia idea`` invocation."""
    command = [
        "idea",
        "--style", args.style,
        "--outfit", args.outfit or "royal",
        "--angle", args.angle or "auto",
        "--magic", args.magic or "none",
    ]
    for option, value in (("--seed", args.seed), ("--steps", args.steps), ("--guidance-interval", args.guidance_interval)):
        if value is not None:
            command += [option, str(value)]
    for flag, enabled in (("--pag", args.pag), ("--auto-gate", args.auto_gate), ("--puck", args.puck)):
        if enabled:
            command.append(flag)
    command += ["--", idea]
    return command


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    idea = " ".join(args.idea).strip()
    if not idea:
        raise BridgeError("请输入中文生图想法")
    return emilia_main(_idea_command(args, idea))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BridgeError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        raise SystemExit(1)
