"""Three-stage pipeline for true-cardinality analysis.

Stages:
  cardinalities  Run EXPLAIN with true-cardinality pragmas, save *.hints.json
  exec           Run normal + hinted queries, save *.exec.json
  draw           Read hints+exec files, produce plots
  all            Run all three stages in order

Usage:
    python3 main.py cardinalities ~/ydb/queries
    python3 main.py exec ~/ydb/queries
    python3 main.py draw ~/ydb/queries
    python3 main.py all ~/ydb/queries [-o out_dir] [-f]
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import signal
from pathlib import Path
from typing import List
import time
import json

logger = logging.getLogger(__name__)

from client import YdbClient


def collect_sql_files(target: Path) -> List[Path]:
    if target.is_dir():

        def extract_int_from_name(name) -> int | None:
            if name.isdigit():
                return int(name)
            if name[:-1].isdigit():
                return int(name[:-1])
            return None

        def _filter(path):
            name = path.stem
            if extract_int_from_name(name) is not None:
                return True
            return False

        filtered = list(filter(_filter, sorted(target.glob("*.sql"))))
        return sorted(filtered, key=lambda x: extract_int_from_name(x.stem) or 0)
    return [target]


from theories import TheoriesRunner
from providers import ProviderFactory

finish_gracefully = False
last_sigint_time = time.time()
client: YdbClient | None = None


def new_runtime():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("target", type=Path, help="SQL file or directory of SQL files")
    ap.add_argument("-o", "--out", type=Path, default=Path("py_out"))
    ap.add_argument("-q", "--quick-mode", action="store_true", help="Run in quick mode")
    ap.add_argument("-s", "--skip", type=str, default="")
    ap.add_argument(
        "-t", "--theories-config", type=Path, default=Path("theories.conf.json")
    )
    ap.add_argument("-l", "--log-path", type=Path, default=Path("log.txt"))
    args = ap.parse_args()

    _configure_logging(args.log_path)

    targets = collect_sql_files(args.target)
    if not targets:
        logger.error("no .sql files found at %s", args.target)
        return 1

    args.out.mkdir(exist_ok=True)
    skip = args.skip.split(",")
    logger.info("skip %s", skip)
    try:
        global client
        if not args.quick_mode:
            client = YdbClient()
        providers = ProviderFactory(
            client=client,
            working_dir=args.out / "providers",
            quick_mode=args.quick_mode,
        )
        theories_settings = {}
        if args.theories_config:
            theories_settings = json.loads(args.theories_config.read_text())
        theories = TheoriesRunner(
            providers, working_dir=args.out / "theories", settings=theories_settings
        )
        for target in targets:
            if target.stem in skip:
                logger.info("skipping %s", target)
                continue
            if not finish_gracefully:
                theories.run(target.stem, sql=target)
        theories.finish()
    finally:
        if client is not None:
            client.close()


def _configure_logging(filename) -> None:
    level = os.environ.get("PYCLIENT_LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        filename=filename,
    )


def signal_handler(sig, frame):
    global last_sigint_time
    now = time.time()
    if now - last_sigint_time > 0.5:
        global finish_gracefully
        finish_gracefully = True
        logger.info("finishing gracefully")
        last_sigint_time = now
    else:
        logger.info("Two sigints a time, quitting")
        if client is not None:
            client.close()
        sys.exit(0)


def main() -> int:
    signal.signal(signal.SIGINT, signal_handler)
    new_runtime()
    return 0


if __name__ == "__main__":
    sys.exit(main())
