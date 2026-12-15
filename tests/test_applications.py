import pytest

# ---------- health ----------

def test_health_check_reports_database_connected(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "connected"}


# ---------- create / read ----------

def test_create_application_returns_201_and_defaults(client):
    response = client.post(
        "/applications",
        json={"company": "Google", "role": "SWE Intern"}
    )

    assert response.status_code == 201
    body = response.json()
    assert body["id"] > 0
    assert body["company"] == "Google"
    assert body["status"] == "Applied"
    assert body["applied_on"]
    assert body["created_at"]


def test_create_rejects_empty_company(client):
    response = client.post(
        "/applications",
        json={"company": "", "role": "SWE Intern"}
    )

    assert response.status_code == 422


def test_create_rejects_invalid_status(client):
    response = client.post(
        "/applications",
        json={"company": "A", "role": "B", "status": "Ghosted"}
    )

    assert response.status_code == 422


def test_get_application_by_id(client, make_application):
    created = make_application(company="Zoho")

    response = client.get(f"/applications/{created['id']}")

    assert response.status_code == 200
    assert response.json()["company"] == "Zoho"


def test_get_missing_application_returns_404(client):
    response = client.get("/applications/9999")

    assert response.status_code == 404
    assert response.json()["detail"] == "Job application not found"


# ---------- update / patch / delete ----------

def test_put_replaces_all_fields(client, make_application):
    created = make_application()

    response = client.put(
        f"/applications/{created['id']}",
        json={
            "company": "NewCo",
            "role": "DevOps Intern",
            "status": "Interview",
            "applied_on": "2026-12-05",
            "notes": "Phone screen booked",
        }
    )

    assert response.status_code == 200
    body = response.json()
    assert body["company"] == "NewCo"
    assert body["status"] == "Interview"
    assert body["notes"] == "Phone screen booked"


def test_patch_changes_only_sent_fields(client, make_application):
    created = make_application(company="Acme", notes="keep me")

    response = client.patch(
        f"/applications/{created['id']}",
        json={"status": "Offer"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "Offer"
    assert body["company"] == "Acme"
    assert body["notes"] == "keep me"


def test_patch_can_clear_optional_field(client, make_application):
    created = make_application(notes="remove me")

    response = client.patch(
        f"/applications/{created['id']}",
        json={"notes": None}
    )

    assert response.status_code == 200
    assert response.json()["notes"] is None


@pytest.mark.parametrize("field", ["company", "role", "status", "applied_on"])
def test_patch_rejects_null_for_required_fields(
    client, make_application, field
):
    created = make_application()

    response = client.patch(
        f"/applications/{created['id']}",
        json={field: None}
    )

    assert response.status_code == 422


def test_patch_missing_application_returns_404(client):
    response = client.patch("/applications/9999", json={"status": "Offer"})

    assert response.status_code == 404


def test_delete_application(client, make_application):
    created = make_application()

    response = client.delete(f"/applications/{created['id']}")

    assert response.status_code == 204
    assert client.get(f"/applications/{created['id']}").status_code == 404


def test_delete_missing_application_returns_404(client):
    assert client.delete("/applications/9999").status_code == 404


# ---------- list: search / filter / sort ----------

def test_list_is_empty_initially(client):
    response = client.get("/applications")

    assert response.status_code == 200
    assert response.json() == []


def test_list_default_order_is_newest_applied_first(
    client, make_application
):
    make_application(company="Old", applied_on="2026-01-01")
    make_application(company="New", applied_on="2026-12-01")

    companies = [a["company"] for a in client.get("/applications").json()]

    assert companies == ["New", "Old"]


def test_list_sort_oldest_and_company(client, make_application):
    make_application(company="beta", applied_on="2026-02-01")
    make_application(company="Alpha", applied_on="2026-03-01")

    oldest = [
        a["company"]
        for a in client.get("/applications?sort=oldest").json()
    ]
    by_company = [
        a["company"]
        for a in client.get("/applications?sort=company").json()
    ]

    assert oldest == ["beta", "Alpha"]
    assert by_company == ["Alpha", "beta"]


def test_list_filter_by_status(client, make_application):
    make_application(company="A", status="Applied")
    make_application(company="B", status="Offer")

    response = client.get("/applications?status=Offer")

    assert [a["company"] for a in response.json()] == ["B"]


def test_list_rejects_invalid_status_filter(client):
    assert client.get("/applications?status=Nope").status_code == 422


def test_list_search_matches_company_role_and_notes(
    client, make_application
):
    make_application(company="Tesla", role="Embedded Engineer")
    make_application(company="Infosys", role="Analyst", notes="remote IoT")
    make_application(company="Wipro", role="Tester")

    by_company = client.get("/applications?q=tesla").json()
    by_role = client.get("/applications?q=embedded").json()
    by_notes = client.get("/applications?q=iot").json()

    assert [a["company"] for a in by_company] == ["Tesla"]
    assert [a["company"] for a in by_role] == ["Tesla"]
    assert [a["company"] for a in by_notes] == ["Infosys"]


def test_list_pagination(client, make_application):
    for index in range(5):
        make_application(company=f"Co{index}", applied_on=f"2026-12-0{index + 1}")

    page = client.get("/applications?limit=2&offset=1").json()

    assert len(page) == 2


def test_list_rejects_bad_limit(client):
    assert client.get("/applications?limit=0").status_code == 422


# ---------- stats ----------

def test_stats_for_empty_database(client):
    response = client.get("/applications/stats")

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 0
    assert body["response_rate"] == 0.0
    assert body["offer_rate"] == 0.0
    assert body["by_status"] == {
        "Applied": 0,
        "Interview": 0,
        "Assessment": 0,
        "Offer": 0,
        "Rejected": 0,
    }


def test_stats_counts_and_rates(client, make_application):
    make_application(status="Applied")
    make_application(status="Applied")
    make_application(status="Interview")
    make_application(status="Offer")

    body = client.get("/applications/stats").json()

    assert body["total"] == 4
    assert body["by_status"]["Applied"] == 2
    assert body["by_status"]["Interview"] == 1
    assert body["by_status"]["Offer"] == 1
    assert body["response_rate"] == 50.0
    assert body["offer_rate"] == 25.0


def test_stats_route_is_not_treated_as_an_id(client):
    # Guards against /applications/{id} swallowing /applications/stats.
    assert client.get("/applications/stats").status_code == 200
