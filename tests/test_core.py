import json

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from src import core
from src.core import answer, ingest, vector_store
from src.gemini import SENSITIVE


@pytest.fixture()
def indexed(monkeypatch, tmp_path):
    monkeypatch.setattr(core, "LOGS", tmp_path / "logs")
    store = vector_store(tmp_path / "index")
    ingest(store)
    return store


def test_ingest_edit_remove_and_reopen(tmp_path):
    kb = tmp_path / "kb"
    kb.mkdir()
    guide = kb / "guide.txt"
    guide.write_text("Title: Badge Printer\n\nThe badge printer uses blue labels.", encoding="utf-8")
    store = vector_store(tmp_path / "index")
    assert ingest(store, kb)["chunks"] == 1
    assert ingest(store, kb)["changed"] == 0
    previous = set(store.get()["ids"])

    guide.write_text("Title: Badge Printer\n\nThe badge printer uses gold labels.", encoding="utf-8")
    assert ingest(store, kb)["changed"] == 1
    reopened = vector_store(tmp_path / "index")
    row = reopened.get()
    assert len(row["ids"]) == 1
    assert previous.isdisjoint(row["ids"])
    assert "gold labels" in row["documents"][0]
    assert "blue labels" not in row["documents"][0]

    guide.write_text("", encoding="utf-8")
    stats = ingest(store, kb)
    assert stats["skipped"] == ["guide.txt"] and stats["chunks"] == 0
    guide.write_text("Badge printer paper is stocked in the supply room.", encoding="utf-8")
    ingest(store, kb)
    guide.unlink()
    stats = ingest(store, kb)
    assert stats["removed"] == 1 and stats["chunks"] == 0


def test_pdf_ingestion_and_citation(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "LOGS", tmp_path / "logs")
    kb = tmp_path / "kb"
    kb.mkdir()
    pdf = PdfWriter()
    page = pdf.add_blank_page(width=400, height=200)
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({
            NameObject("/F1"): DictionaryObject({
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }),
        }),
    })
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 20 100 Td (The badge printer uses gold labels.) Tj ET")
    page[NameObject("/Contents")] = stream
    pdf.write(kb / "badge.pdf")
    store = vector_store(tmp_path / "index")
    assert ingest(store, kb)["chunks"] == 1
    result = answer("Which labels does the badge printer use?", store=store)
    assert result["sources"] == ["badge.pdf"]
    assert "gold labels" in result["answer"]
    assert "PDF page 1, passage 1" in result["answer"]


def test_known_fact_and_citations(indexed):
    result = answer("How do I reset my password?", store=indexed)
    assert "at least 14 characters" in result["answer"]
    assert result["sources"] == ["01_password_reset.txt"]
    assert "Reset your password, passage 1" in result["answer"]


def test_followup_and_new_topic(indexed):
    first = answer("How do I connect to VPN from home?", store=indexed)
    history = [{"topic": first["topic"]}]
    followup = answer("What if that does not work?", history=history, store=indexed)
    assert "Restart the VPN client" in followup["answer"]
    assert followup["sources"] == ["02_vpn_setup.txt"]
    new_topic = answer("What if Wi-Fi does not work?", history=history, store=indexed)
    assert new_topic["sources"] == ["03_wifi.txt"]
    cleared = answer("What if that does not work?", store=indexed)
    assert cleared["status"] == "abstained"


@pytest.mark.parametrize("question", ["What is the cafeteria lunch menu?", "What does a VPN license cost?"])
def test_unanswerable(indexed, question):
    result = answer(question, store=indexed)
    assert result["status"] == "abstained"
    assert not result["passages"] and not result["sources"]
    assert "Contact the IT service desk" in result["answer"]


def test_newer_policy_wins_vpn_conflict(indexed):
    result = answer("Which VPN profile should I use?", store=indexed)
    procedure, conflict = result["answer"].split("**Policy conflict**")
    assert "Engineering-Remote" in procedure and "Engineering-Old" not in procedure
    assert "Legacy VPN Guide" in conflict and "Remote VPN Setup" in conflict
    assert "latest dated guide" in conflict
    assert set(result["sources"]) == {"02_vpn_setup.txt", "10_vpn_legacy.txt"}


def test_undated_conflict_abstains(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "LOGS", tmp_path / "logs")
    kb = tmp_path / "kb"
    kb.mkdir()
    for name, profile in [("First", "A"), ("Second", "B")]:
        (kb / f"{name}.txt").write_text(
            f"Title: {name} VPN guide\nTopic: vpn\nSection: VPN profile\n"
            f"Intent: setup\nConflict: vpn-profile={profile}\n\nSelect VPN profile {profile}.",
            encoding="utf-8",
        )
    store = vector_store(tmp_path / "index")
    ingest(store, kb)
    result = answer("Which VPN profile should I use?", store=store)
    assert result["status"] == "abstained"
    assert result["sources"] == ["First.txt", "Second.txt"]
    assert "guides disagree" in result["answer"] and "Select VPN profile" not in result["answer"]


def test_security_takes_priority(indexed):
    result = answer("I clicked a link in a phishing email and the VPN stopped working.", store=indexed)
    assert result["category"] == "escalation advice"
    assert result["sources"] == ["08_phishing.txt"]
    assert "call the security hotline immediately" in result["answer"]


def test_log_keeps_query_private_and_records_response(indexed):
    question = "Cafeteria passcode: confidential-sample"
    result = answer(question, store=indexed)
    event = (core.LOGS / "events.jsonl").read_text(encoding="utf-8")
    assert "confidential-sample" not in event and "Cafeteria" not in event
    record = json.loads(event)
    assert record["response"] == result["answer"]
    assert record["query_id"] and isinstance(record["elapsed_seconds"], float)
    assert record["retrieved_document_ids"] == []
    assert SENSITIVE.search(question)
    assert not SENSITIVE.search("What if my password is not working?")


def test_gemini_failure_falls_back_to_grounded_answer(indexed):
    class UnavailableSelector:
        def select(self, *_):
            raise RuntimeError("Unlogged failure")

    result = answer("How do I reset my password?", store=indexed, llm=UnavailableSelector())
    assert result["mode"] == "local fallback"
    assert result["model_error"] == "RuntimeError"
    assert result["sources"] == ["01_password_reset.txt"]
