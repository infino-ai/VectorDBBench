import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, NonNegativeInt, PositiveInt

from ..api import DBCaseConfig, DBConfig, MetricType

DEFAULT_WARM_PATH = str(Path(tempfile.gettempdir()) / "vectordb_bench" / "warm")


class WarmConfig(DBConfig):
    """WARM is embedded: `path` is the directory that holds the index files."""

    db_label: str
    path: str = DEFAULT_WARM_PATH

    def to_dict(self) -> dict:
        return {"path": self.path}


class WarmIndexConfig(BaseModel, DBCaseConfig):
    """WARM graph index parameters.

    `m` is the HNSW M of the shared board configuration; WARM's `degree` is the out-degree of its
    single-layer graph, which matches HNSW's layer-0 degree 2*M. `ef_construction` is `build_ef`.
    `ef_search` is the candidate pool size and `rerank` how many pool candidates are re-scored with
    the residual code; 0 selects `rerank = max(ef, k)`, re-scoring the whole pool. Recall only reaches
    its ceiling when rerank covers the pool, so the sweep parameter is `ef_search` alone.
    `build_profile` is WARM's insertion schedule. warm-python 0.7 made the faster `standard` profile the
    default and costs about one recall point at every ef; `max-recall` builds the 0.6.x graph.
    `residency` is how each search process holds the saved index: `heap` loads a private copy, `mapped`
    shares one read-only mapping across processes. It is not part of the build, so it stays out of
    `index_param` and a saved index can be reused under either.
    `fit_from_disk` keeps the float32 matrix `fit` reads in a file beside the chunks, so the kernel can
    page it instead of holding it in memory beside fit's own working copy. The index is unchanged.
    """

    metric_type: MetricType | None = None
    m: PositiveInt = 16
    ef_construction: PositiveInt = 300
    ef_search: PositiveInt = 128
    rerank: NonNegativeInt = 0
    code_bits: Literal[4, 8] = 4
    residual_bits: Literal[0, 4, 8] = 8
    threads: NonNegativeInt = 0
    build_profile: Literal["max-recall", "high", "balanced", "standard", "fast"] = "max-recall"
    residency: Literal["heap", "mapped", "prefaulted"] = "heap"
    fit_from_disk: bool = False

    def parse_metric(self) -> str:
        if self.metric_type == MetricType.L2:
            return "euclidean"
        if self.metric_type == MetricType.IP:
            return "ip"
        if self.metric_type in (MetricType.COSINE, None):
            return "angular"
        msg = f"Unsupported metric type: {self.metric_type}"
        raise ValueError(msg)

    def index_param(self) -> dict:
        return {
            "metric": self.parse_metric(),
            "degree": 2 * self.m,
            "build_ef": self.ef_construction,
            "code_bits": self.code_bits,
            "residual_bits": self.residual_bits,
            "threads": self.threads,
            "build_profile": self.build_profile,
        }

    def load_param(self) -> dict:
        """Keyword arguments of `VectorIndex.load`; heap passes none, as warm-python 0.6 takes no option."""
        return {} if self.residency == "heap" else {"residency": self.residency}

    def search_param(self) -> dict:
        return {"ef": self.ef_search, "rerank": self.rerank}
