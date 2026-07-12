"""REST API coverage for DiBiDB."""

from fastapi.testclient import TestClient

from api.main import app, collections


def test_openapi_branding_is_dibidb():
    schema = app.openapi()

    assert schema["info"]["title"] == "DiBiDB API"
    assert schema["info"]["contact"]["name"] == "Arastu Thakur"
    assert schema["info"]["contact"]["url"] == "https://github.com/arastuthakur/dibidb"
    assert schema["info"]["license"]["name"] == "No license"


def test_api_collection_vector_search_reindex_recall_and_save():
    collections.clear()
    client = TestClient(app)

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
