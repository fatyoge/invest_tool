"""事件聚类（路线 A，抗稀释 v2）。

打分后，对 list[ScoredItem] 按 (event_type, 标题+摘要词形相似度) 聚类：
同一事件被多家不同角度报道 → 塌缩成 1 个 EventCluster，其 materiality=max 主导聚合，
不再被简单平均稀释。

v1 相似度为词形（shingles + jaccard，复用 prep/dedup），不上 embeddings——
保持离线可测、不增依赖。已知限：同义改写（不同措辞的同事件）可能不聚类，
记录于 spec §13；embeddings 留 phase 8。

确定性：union-find 与输入顺序无关；输出按原始下标稳定排序。
"""
from __future__ import annotations
from sentiment_thermometer.models import ScoredItem, EventCluster, make_event_cluster
from sentiment_thermometer.prep.dedup import shingles, jaccard


class _DSU:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:   # 路径压缩
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def _cluster_text(s: ScoredItem) -> str:
    return f"{s.raw.title} {s.summary}".strip()


def _components(entries: list[tuple[int, ScoredItem]], threshold: float, k: int) -> list[list[tuple[int, ScoredItem]]]:
    """对同 event_type 桶内条目按 jaccard ≥ threshold 做连通分量。"""
    n = len(entries)
    dsu = _DSU(n)
    sh = [shingles(_cluster_text(s), k) for _, s in entries]
    for i in range(n):
        for j in range(i + 1, n):
            if jaccard(sh[i], sh[j]) >= threshold:
                dsu.union(i, j)
    groups: dict[int, list[tuple[int, ScoredItem]]] = {}
    for i, entry in enumerate(entries):
        groups.setdefault(dsu.find(i), []).append(entry)
    return list(groups.values())


def cluster_events(scored: list[ScoredItem], cfg) -> list[ScoredItem | EventCluster]:
    min_size = cfg.cluster_min_size
    threshold = cfg.cluster_jaccard_threshold
    k = cfg.cluster_shingle_k

    # 1) 按 event_type 分桶（保留原始下标）
    by_type: dict = {}
    for idx, s in enumerate(scored):
        by_type.setdefault(s.event_type, []).append((idx, s))

    # 2) 桶内连通分量 → 聚类/单例
    tagged: list[tuple[int, ScoredItem | EventCluster]] = []
    for entries in by_type.values():
        for group in _components(entries, threshold, k):
            group.sort(key=lambda os: os[0])          # 成员按原始下标稳定
            members = [s for _, s in group]
            if len(members) >= min_size:
                tagged.append((group[0][0], make_event_cluster(members)))
            else:
                for oi, s in group:
                    tagged.append((oi, s))

    # 3) 按原始下标恢复整体顺序
    tagged.sort(key=lambda t: t[0])
    return [item for _, item in tagged]
