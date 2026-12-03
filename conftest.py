import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DEMO_MODE", "true")
os.environ["LLM_PROVIDER"] = "mock"

from app.claims.extractor import ClaimExtractor  # noqa: E402
from app.config import Settings  # noqa: E402
from app.detection.inference import HallucinationDetector  # noqa: E402
from app.generation.llm import BaseLLM, MockLLM  # noqa: E402
from app.retrieval.embeddings import HashingEmbedder  # noqa: E402
from app.retrieval.vector_store import Retriever  # noqa: E402
from app.verification.verifier import EvidenceVerifier  # noqa: E402
from app.workflow.graph import HallucinationPipeline  # noqa: E402

KB_DIR = ROOT / "data" / "knowledge_base"


class ScriptedLLM(BaseLLM):
    """Deterministic stand-in for a real LLM: returns queued replies (unit tests never call a real model)."""

    provider = "scripted"

    def __init__(self, replies=None):
        super().__init__(model="test")
        self.replies = list(replies or [])
        self.prompts = []

    @property
    def is_real(self):  # behaves like a real model for the modules that check it
        return True

    def generate(self, prompt, system=None, max_tokens=None, temperature=None):
        self.prompts.append(prompt)
        return self.replies.pop(0) if self.replies else ""


@pytest.fixture(scope="session")
def retriever():
    return Retriever.from_directory(KB_DIR, HashingEmbedder(), top_k=5)


@pytest.fixture()
def settings():
    return Settings()


@pytest.fixture()
def pipeline(retriever, settings):
    settings.demo_mode = True
    llm = MockLLM()
    return HallucinationPipeline(
        settings=settings,
        llm=llm,
        retriever=retriever,
        extractor=ClaimExtractor(llm, mode="rules"),
        detector=HallucinationDetector("baseline", settings, llm),
        verifier=EvidenceVerifier("heuristic", llm, settings),
    )
