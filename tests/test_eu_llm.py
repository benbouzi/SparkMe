import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

from src.utils.llm.models import gcp


@pytest.fixture
def gcp_env(monkeypatch):
    monkeypatch.setenv("GCP_PROJECT", "my-project")
    monkeypatch.setenv("GCP_REGION", "europe-west9")
    monkeypatch.delenv("GCP_CREDENTIALS", raising=False)
    google_auth = pytest.importorskip("google.auth")
    monkeypatch.setattr(google_auth, "default",
                        lambda scopes=None: ("adc-credentials", "my-project"))


def test_application_default_credentials_without_key_file(gcp_env):
    settings = gcp.load_gcp_settings()
    assert settings.credentials == "adc-credentials"
    assert settings.region == "europe-west9"


@pytest.mark.parametrize("region,ok", [("europe-west9", True), ("eu", True),
                                        ("us-central1", False), ("us-east5", False)])
def test_eu_residency_guard(gcp_env, monkeypatch, region, ok):
    monkeypatch.setenv("REQUIRE_EU_DATA_RESIDENCY", "true")
    monkeypatch.setenv("GCP_REGION", region)
    if ok:
        assert gcp.load_gcp_settings().region == region
    else:
        with pytest.raises(ValueError, match="outside the European Union"):
            gcp.load_gcp_settings()


def test_claude_engine_sends_messages_api_parameters(gcp_env, monkeypatch):
    calls = {}

    class FakeMessages:
        def create(self, **kwargs):
            calls.update(kwargs)
            usage = SimpleNamespace(input_tokens=10, output_tokens=5)
            return SimpleNamespace(content=[SimpleNamespace(text="ok")], usage=usage)

    class FakeAnthropicVertex:
        def __init__(self, project_id, region, credentials):
            calls["client"] = (project_id, region, credentials)
            self.messages = FakeMessages()

    fake = types.ModuleType("anthropic")
    fake.AnthropicVertex = FakeAnthropicVertex
    monkeypatch.setitem(sys.modules, "anthropic", fake)

    from src.utils.llm.engines import get_engine
    engine = get_engine("claude-some-model@20250101", base_url=None)
    response = engine.invoke("Bonjour")

    assert response.content == "ok"
    assert calls["client"] == ("my-project", "europe-west9", "adc-credentials")
    assert calls["max_tokens"] == 8192
    assert "max_tokens_to_sample" not in calls and "base_url" not in calls


def test_vertex_embeddings_batches_and_dimension(monkeypatch):
    pytest.importorskip("vertexai")
    from src.content.embeddings.embedding_service import VertexEmbeddingBackend

    class FakeModel:
        def __init__(self):
            self.batches = []

        def get_embeddings(self, inputs, output_dimensionality):
            self.batches.append(len(inputs))
            return [SimpleNamespace(values=[0.1] * output_dimensionality) for _ in inputs]

    model = FakeModel()
    backend = VertexEmbeddingBackend(model=model)
    vectors = backend.get_embeddings_batch([f"t{i}" for i in range(230)])

    assert backend.get_embedding_dimension() == 768
    assert model.batches == [100, 100, 30]
    assert len(vectors) == 230 and vectors[0].dtype == np.float32 and vectors[0].shape == (768,)
