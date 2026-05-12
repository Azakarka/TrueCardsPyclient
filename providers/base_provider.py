from client import YdbClient

from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, ClassVar, Generic, Iterator, Type, TypeVar, cast

import json
from dacite import from_dict

import hashlib


K = TypeVar("K")
S = TypeVar("S")


def _get_cache_key(key: Any) -> str:
    raw = json.dumps(asdict(key))
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


class BaseProvider(Generic[K, S]):
    KEY_TYPE: ClassVar[Type[Any] | None] = None
    STATE_TYPE: ClassVar[Type[Any] | None] = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        missing = [
            name
            for name in ("KEY_TYPE", "STATE_TYPE")
            if getattr(cls, name, None) is None
        ]
        if missing:
            raise TypeError(
                f"{cls.__name__} must set class attribute(s): {', '.join(missing)}. "
                f"Example:\n"
                f"    class {cls.__name__}(BaseProvider):\n"
                f"        KEY_TYPE = MyCacheKey\n"
                f"        STATE_TYPE = MyState\n"
            )

    def __init__(self, client: YdbClient, working_dir: Path, quick_mode: bool):
        self.client = client
        self.working_dir = working_dir
        self.working_dir.mkdir(exist_ok=True)
        self.quick_mode = quick_mode

    def _get_cache_path(self, key: K) -> Path:
        return self.working_dir / (_get_cache_key(key) + ".json")

    def save_to_cache(self, key: K, value: S) -> None:
        self._get_cache_path(key).write_text(
            json.dumps(
                {"key": asdict(cast(Any, key)), "value": asdict(cast(Any, value))},
                indent=2,
                ensure_ascii=False,
            )
        )

    def load_from_cache(self, key: K) -> S | None:
        path = self._get_cache_path(key)
        if not path.exists():
            return None
        kv = json.loads(path.read_text())
        return from_dict(cast(Type[S], self.STATE_TYPE), kv["value"])

    def delete_from_cache(self, key: K) -> None:
        self._get_cache_path(key).unlink()

    def find_by_lambda(self, pred: Callable[[K], bool]) -> Iterator[tuple[K, S]]:
        for path in self.working_dir.glob("*.json"):
            kv = json.loads(path.read_text())
            key = from_dict(cast(Type[K], self.KEY_TYPE), kv["key"])
            if pred(key):
                yield key, from_dict(cast(Type[S], self.STATE_TYPE), kv["value"])
