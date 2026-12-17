from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from webdev_search.api.app import create_app
from webdev_search.corpus import Document, save_documents
from webdev_search.engine import SearchEngine
from webdev_search.index.inverted_index import build_index
from webdev_search.paths import Paths
from webdev_search.preprocess.analyzer import Analyzer


@pytest.fixture
def client(corpus: list[Document], tmp_path: Path) -> TestClient:
    paths = Paths(tmp_path)
    save_documents(corpus, paths.documents)
    build_index(corpus, Analyzer()).save(paths.inverted_index)
    return TestClient(create_app(SearchEngine(paths)))


def test_search_returns_the_ui_contract(client: TestClient) -> None:
    response = client.get("/api/search", params={"q": "block scoped let", "k": 2, "system": "bm25"})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"hits", "latencyMs"}
    top = body["hits"][0]
    assert set(top) == {"docId", "title", "url", "section", "snippet", "score"}
    assert top["docId"] == "Web/JavaScript/let"
    assert top["snippet"] == "The let declaration declares a block-scoped local variable."
    assert len(body["hits"]) <= 2


def test_missing_dense_index_is_a_clear_503(client: TestClient) -> None:
    response = client.get("/api/search", params={"q": "flexbox", "system": "dense"})
    assert response.status_code == 503
    assert "webdev-search index --dense" in response.json()["detail"]


def test_unknown_system_and_empty_query_are_rejected(client: TestClient) -> None:
    assert client.get("/api/search", params={"q": "x", "system": "google"}).status_code == 422
    assert client.get("/api/search", params={"q": ""}).status_code == 422
