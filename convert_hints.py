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
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional
import time
import csv

from client import ExplainResult

from dataclasses import asdict
from dacite import from_dict

logger = logging.getLogger(__name__)

def move_to_new_schema():
    dir = Path("/home/azakarka/ydb/pyclient/pyclient_out/")
    for file in dir.glob("*.plan.json"):
        logger.info("got %s", file.name)
        plan = json.loads(file.read_text())
        res = ExplainResult(query_name=file.name.split('.')[0], plan=plan, query_ast="", success=True)
        new_file = dir / file.name.replace(".plan.json", ".new_plan.json")
        new_file.write_text(json.dumps(asdict(res), indent=2))

def new_schema_into_old_schema():
    dir = Path("/home/azakarka/ydb/pyclient/pyclient_out/")
    for file in dir.glob("*.new_plan.json"):
        logger.info("got %s", file.name)
        plan = from_dict(ExplainResult, json.loads(file.read_text()))
        new_file = dir / file.name.replace(".new_plan.json", ".plan.json")
        new_file.write_text(json.dumps(asdict(plan), indent=2))

def delete_new_schema():
    dir = Path("/home/azakarka/ydb/pyclient/pyclient_out/")
    for file in dir.glob("*.new_plan.json"):
        logger.info("got %s", file.name)
        file.unlink()

def delete_files():
    dir = Path("/home/azakarka/ydb")
    for file in dir.glob("*.csv"):
        logger.info("got %s", file.name)
        file.unlink()

def remake_csv_files():
    csv.field_size_limit(sys.maxsize)
    dir = Path("/home/azakarka/ydb/data")
    for file in dir.glob("*.csv"):
        if file.name.endswith(".new.csv"):
            continue
        logger.info("got %s", file.name)
        txt = file.read_text()
        txt = csv.reader(txt.splitlines())
        new_file = dir / file.name.replace(".csv", ".new.csv")
        csv.writer(new_file.open("w"), delimiter=",", dialect='excel').writerows(txt)

def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    remake_csv_files()

if __name__ == "__main__":
    sys.exit(main())
