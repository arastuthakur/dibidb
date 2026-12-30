"""REST API coverage for DiBiDB."""

from fastapi.testclient import TestClient

from dibidb.server import create_app

API_KEY = "test-token-for-dibidb-integration-checks"


def test_openapi_branding_is_dibidb(tmp_path):
    app = create_app(data_dir=tmp_path, api_key=API_KEY)
    schema = app.openapi()

    assert schema["info"]["title"] == "DiBiDB API"
    assert schema["info"]["contact"]["name"] == "Arastu Thakur"
    assert schema["info"]["contact"]["url"] == "https://github.com/arastuthakur/dibidb"
    assert schema["info"]["license"]["name"] == "No license"


def test_api_collection_vector_search_reindex_recall_and_save(tmp_path):
    app = create_app(data_dir=tmp_path, api_key=API_KEY)
    client = TestClient(app, headers={"Authorization": f"Bearer {API_KEY}"})

    create_response = client.post(
        "/collections",
        json={"name": "api_docs", "dimension": 4, "index_type": "hnsw"},
    )
    assert create_response.status_code == 201
    assert create_response.json()["index_type"] == "hnsw"

    batch_response = client.post(
        "/collections/api_docs/vectors/batch",
        json={
            "vectors": [
                {"id": "doc-1", "vector": [1, 0, 0, 0], "metadata": {"tenant": "acme", "year": 2026}},
                {"id": "doc-2", "vector": [0, 1, 0, 0], "metadata": {"tenant": "globex", "year": 2024}},
                {"id": "doc-3", "vector": [0.9, 0.1, 0, 0], "metadata": {"tenant": "acme", "year": 2025}},
            ]
        },
    )
    assert batch_response.status_code == 201
    assert batch_response.json()["count"] == 3

    search_response = client.post(
        "/collections/api_docs/search",
        json={
            "vector": [1, 0, 0, 0],
            "k": 2,
            "filter": {"tenant": "acme", "year": {"$gte": 2025}},
            "filter_strategy": "auto",
        },
    )
    assert search_response.status_code == 200
    assert [item["id"] for item in search_response.json()["results"]] == ["doc-1", "doc-3"]

    reindex_response = client.post(
        "/collections/api_docs/reindex",
        json={"index_type": "ivf", "ivf_nlist": 2, "ivf_nprobe": 2},
    )
    assert reindex_response.status_code == 200
    assert reindex_response.json()["to_index"] == "ivf"

    recall_response = client.post(
        "/collections/api_docs/recall",
        json={"queries": [[1, 0, 0, 0], [0, 1, 0, 0]], "k": 1},
    )
    assert recall_response.status_code == 200
    assert recall_response.json()["queries"] == 2.0

    save_response = client.post("/collections/api_docs/save")
    assert save_response.status_code == 200
    assert save_response.json()["name"] == "api_docs"

    with TestClient(create_app(data_dir=tmp_path, api_key=API_KEY), headers=client.headers) as restarted:
        assert restarted.get("/collections/api_docs").json()["count"] == 3
        assert restarted.delete("/collections/api_docs").status_code == 204
        assert restarted.post("/collections/api_docs/load").status_code == 404


def test_required_api_key_and_body_limit(tmp_path):
    client = TestClient(create_app(data_dir=tmp_path, api_key=API_KEY))
    assert client.get("/health").status_code == 200
    response = client.get("/collections")
    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"
    assert client.get("/collections", headers={"Authorization": "Bearer wrong"}).status_code == 401

    def body():
        for _ in range(9):
            yield b" " * (1024 * 1024)

    response = client.post(
        "/collections",
        content=body(),
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
    )
    assert response.status_code == 413


def test_unconfigured_key_only_accepts_loopback(tmp_path, monkeypatch):
    monkeypatch.delenv("DIBIDB_API_KEY", raising=False)
    app = create_app(data_dir=tmp_path)
    client = TestClient(app, base_url="http://localhost", client=("127.0.0.1", 8000))
    assert client.get("/collections").status_code == 200
    assert client.get("/collections", headers={"Origin": "https://example.org"}).status_code == 403
    assert client.get("/collections", headers={"Host": "example.org"}).status_code == 403
    assert TestClient(app, base_url="http://localhost").get("/collections").status_code == 403


def test_auto_persist_create_and_invalid_requests(tmp_path):
    client = TestClient(create_app(data_dir=tmp_path, api_key=API_KEY), headers={"Authorization": f"Bearer {API_KEY}"})
    assert client.post("/collections", json={"name": "new", "dimension": 2, "auto_persist": True}).status_code == 201
    assert client.post("/collections/new/load").status_code == 200
    assert client.post("/collections", json={"name": "New", "dimension": 2}).status_code == 409
    assert client.post("/collections/new/search", json={"vector": [1, 0], "filter": {"$or": "bad"}}).status_code == 400
    assert client.post("/collections/new/reindex", json={"index_type": "ivf_pq"}).status_code == 400
    assert client.get("/collections/new").json()["index_type"] == "flat"
    assert client.post(
        "/collections/new/vectors", content='{"id":"bad","vector":[NaN,0]}',
        headers={"Content-Type": "application/json"},
    ).status_code == 422
