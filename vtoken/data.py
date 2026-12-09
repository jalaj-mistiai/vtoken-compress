"""Datasets.

Both tracks emit the same `Sample`, so one harness runs both.

The public/internal split is enforced in code, not just in the README:
`InternalQA` refuses to load from inside the repository. A policy that is
only written down is a policy that gets violated at 2am.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path

from .types import QType, Sample

REPO_ROOT = Path(__file__).resolve().parents[1]


class QADataset(ABC):
    """A stream of (video, question, known answer)."""

    name: str = "base"
    track: str = "unknown"

    @abstractmethod
    def __iter__(self) -> Iterator[Sample]:
        """Yield samples."""

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def by_type(self) -> dict[QType, int]:
        counts: dict[QType, int] = {q: 0 for q in QType}
        for s in self:
            counts[s.qtype] += 1
        return counts

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"<{self.name} track={self.track}>"


class JsonlQA(QADataset):
    """One JSON object per line.

        {"sample_id": "...", "video_path": "...", "question": "...",
         "answer": "...", "qtype": "temporal", "meta": {}}

    video_path is resolved relative to `video_root` when given, so the
    manifest stays portable across machines.
    """

    name = "jsonl"

    def __init__(
        self,
        path: str | Path,
        video_root: str | Path | None = None,
        limit: int | None = None,
        qtypes: set[QType] | None = None,
    ) -> None:
        self.path = Path(path).resolve()
        self.video_root = Path(video_root).resolve() if video_root else None
        self.limit = limit
        self.qtypes = qtypes
        if not self.path.exists():
            raise FileNotFoundError(self.path)

    def __iter__(self) -> Iterator[Sample]:
        yielded = 0
        with self.path.open() as fh:
            for lineno, line in enumerate(fh, start=1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                try:
                    raw = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{self.path}:{lineno}: {exc}") from exc

                sample = self._to_sample(raw, lineno)
                if self.qtypes and sample.qtype not in self.qtypes:
                    continue
                yield sample
                yielded += 1
                if self.limit is not None and yielded >= self.limit:
                    return

    def _to_sample(self, raw: dict, lineno: int) -> Sample:
        missing = {"sample_id", "question", "answer", "qtype"} - raw.keys()
        if missing:
            raise ValueError(f"{self.path}:{lineno}: missing {sorted(missing)}")

        vp = Path(raw.get("video_path", ""))
        if self.video_root and not vp.is_absolute():
            vp = self.video_root / vp

        return Sample(
            sample_id=str(raw["sample_id"]),
            video_path=vp,
            question=str(raw["question"]),
            answer=str(raw["answer"]),
            qtype=QType(raw["qtype"]),
            meta=raw.get("meta", {}),
        )


class PublicQA(JsonlQA):
    """Open data. May be referenced from the repo and published alongside it."""

    name = "public"
    track = "public"


class InternalQA(JsonlQA):
    """Footage under commercial agreement. Never enters the repository.

    The constructor refuses a manifest located inside the repo tree. That
    makes accidental commits a loud failure instead of a quiet one.
    """

    name = "internal"
    track = "internal"

    def __init__(self, path: str | Path, **kw) -> None:
        resolved = Path(path).resolve()
        if _is_within(resolved, REPO_ROOT):
            raise ValueError(
                f"internal manifest {resolved} is inside the repo ({REPO_ROOT}).\n"
                "Customer footage and its manifests stay outside the tree -- "
                "move it and pass an absolute path."
            )
        super().__init__(resolved, **kw)


class InMemoryQA(QADataset):
    """For tests and smoke runs."""

    name = "memory"
    track = "test"

    def __init__(self, samples: list[Sample]) -> None:
        self.samples = samples

    def __iter__(self) -> Iterator[Sample]:
        return iter(self.samples)

    def __len__(self) -> int:
        return len(self.samples)


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


REGISTRY: dict[str, type[QADataset]] = {
    PublicQA.name: PublicQA,
    InternalQA.name: InternalQA,
}
