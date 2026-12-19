"""Model backend interfaces and a registry. Add a backend with @register('proposer', 'name')."""
from __future__ import annotations

import importlib
from typing import Callable, Protocol

import numpy as np

from ..config import BackendSpec, OrgConfig
from ..types import RawCandidate, VerifyRequest


class Proposer(Protocol):
    name: str
    def propose(self, image: np.ndarray, frame_index: int) -> list[RawCandidate]: ...


class Verifier(Protocol):
    def verify(self, req: VerifyRequest) -> dict: ...   # returns the raw verdict dict


class Embedder(Protocol):
    def embed(self, image: np.ndarray) -> np.ndarray: ...


_REG: dict[str, dict[str, Callable]] = {"proposer": {}, "verifier": {}, "embedder": {}}


def register(kind: str, name: str):
    def deco(fn):
        _REG[kind][name] = fn
        return fn
    return deco


def _build(kind: str, spec: BackendSpec, cfg: OrgConfig):
    from . import stub, openai_compat, sam3, vlm_boxes  # noqa: F401  (registers built-ins)
    if spec.backend not in _REG[kind]:
        raise KeyError(f"unknown {kind} backend {spec.backend!r}; known: {sorted(_REG[kind])}")
    return _REG[kind][spec.backend](cfg, **spec.params)


def build_proposers(cfg: OrgConfig):
    return [_build("proposer", s, cfg) for s in cfg.proposers]


def build_verifier(cfg: OrgConfig):
    return _build("verifier", cfg.verifier, cfg)


def build_embedder(cfg: OrgConfig):
    return _build("embedder", cfg.embedder, cfg)


def load_callable(path: str):
    """'package.module:function' -> function. Lets any in-process model (e.g. Hugging Face) plug in."""
    mod, fn = path.split(":")
    return getattr(importlib.import_module(mod), fn)


@register("proposer", "callable")
def _callable_proposer(cfg, fn: str, name: str = "callable", **kw):
    f = load_callable(fn)

    class P:
        def __init__(self):
            self.name = name

        def propose(self, image, frame_index):
            # f(image, frame_index, classes=[{name,prompt,...}]) -> [RawCandidate | dict]
            out = f(image, frame_index, cfg.classes, **kw)
            return [c if isinstance(c, RawCandidate) else RawCandidate(source=name, **c) for c in out]
    return P()


@register("verifier", "callable")
def _callable_verifier(cfg, fn: str, **kw):
    f = load_callable(fn)

    class V:
        def verify(self, req):
            return f(req, **kw)       # must return the verdict dict
    return V()


@register("embedder", "callable")
def _callable_embedder(cfg, fn: str, **kw):
    f = load_callable(fn)

    class E:
        def embed(self, image):
            return np.asarray(f(image, **kw), dtype=np.float32)
    return E()
