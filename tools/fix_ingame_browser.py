"""CLI: diagnose or repair the WoWS in-game CEF browser on this Windows PC.

Usage:
    python tools/fix_ingame_browser.py --diagnose
    python tools/fix_ingame_browser.py --fix
    python tools/fix_ingame_browser.py --fix --force --game-dir "E:/Games/World_of_Warships"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.ingame_browser import diagnose_ingame_browser, ensure_ingame_browser_access


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="修复/诊断战舰世界内置浏览器无法加载的问题")
    parser.add_argument("--diagnose", action="store_true", help="只输出诊断信息，不修改系统设置")
    parser.add_argument("--fix", action="store_true", help="执行修复（默认行为）")
    parser.add_argument("--force", action="store_true", help="即使游戏日志中没有失败记录也执行修复")
    parser.add_argument("--game-dir", default=None, help="游戏安装目录（默认自动查找）")
    args = parser.parse_args(argv)

    if args.diagnose:
        print(json.dumps(diagnose_ingame_browser(args.game_dir), ensure_ascii=False, indent=2))
        return 0

    result = ensure_ingame_browser_access(
        game_directory=args.game_dir,
        force=args.force,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result.get("repaired"):
        print("修复完成，请重新打开游戏内置浏览器（如仍打开游戏，可先关闭再打开内置浏览器页面）。")
        return 0
    reason = result.get("reason", "")
    if reason == "no_cef_failures":
        print("未在游戏内置浏览器日志中发现网络失败；如需强制处理可加 --force。")
    elif reason == "no_change_needed":
        print("没有可应用的修复（可能已修复，或直连不可用）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
