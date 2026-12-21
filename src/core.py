import hashlib
import hmac
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from threading import RLock

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

BASE = Path(__file__).resolve().parents[1]
KB = BASE / "knowledge_base"
DB = BASE / "vector_db"
LOGS = BASE / "logs"
INDEX_LOCK = RLock()
LOG_KEY = os.urandom(32)
load_dotenv(BASE / ".env")

TOPICS = {
    "phishing": r"phish\w*|suspicious (?:email|message|link)|clicked (?:on )?(?:a |the )?link|unexpected attachment",
    "security incident": r"compromis\w*|hacked|malware|widespread outage|lost (?:my |a )?(?:laptop|device)",
    "escalation": r"escalat\w*|ticket\w*|service desk|help portal|contact support|report an issue",
    "mfa": r"mfa|multi[- ]factor(?: authentication)?|2fa|two[- ]factor(?: authentication)?|authenticator|one[- ]time code",
    "password": r"password\w*|forgot (?:my )?credentials|locked out",
    "vpn": r"vpn|virtual private network|engineering-(?:remote|old)",
    "wifi": r"wi[- ]?fi|wireless|engineering-staff",
    "email": r"e[- ]?mail|mail app|outlook|work inbox",
    "laptop": r"laptop\w*|device (?:setup|enrollment)|company computer",
    "remote work": r"remote work|public computer\w*|shared computer\w*|work(?:ing)? (?:remotely|from home)",
}
TOPICS = {topic: re.compile(rf"\b(?:{pattern})\b", re.I) for topic, pattern in TOPICS.items()}
FAILURE = re.compile(
    r"\b(?:fail\w*|(?:not|doesn.t|won.t) (?:work\w*|connect\w*|arriv\w*|sync\w*)|"
    r"unable(?: to)?|cannot|can.t|locked out|stopped working|problem\w*|lost|still|retry)\b",
    re.I,
)
POLICY = re.compile(r"\b(?:polic\w*|allow\w*|permitted|required|rule\w*|acceptable)\b", re.I)
FOLLOWUP = re.compile(
    r"\s*(?:what (?:if (?:that|it)\b.*|next|should i do next)|then what|"
    r"(?:that|it) (?:still|didn.t|doesn.t|does not|won.t)\b.*|"
    r"how (?:do i|can i) (?:fix|retry|report) (?:that|it))\s*[?!.]*\s*", re.I
)
STOP = set("""
    a an and any are about at be been by can could company corporate did do does doing for from get go had
    has have help how i if in into is it me my need of on or our please should some that the their then
    there these they this to up use using was we were what when where which who why will with work working
    would you your setup set configure configuration connect connection install join log login sign access
    home not still next new start issue problem unresolved working received receive trying tries try make
    want able same over again right approved support instructions steps fix verify currently can t
""".split())
WORD_ALIASES = {
    "connecting": "connect", "configuring": "configure", "joining": "join",
    "resetting": "reset", "forgotten": "forgot", "forget": "forgot", "syncing": "sync",
    "synchronization": "sync", "synchronize": "sync", "profiles": "profile",
    "devices": "device", "computers": "computer", "accounts": "account",
    "prompts": "prompt", "reporting": "report", "clicked": "click", "hacked": "compromise",
    "compromised": "compromise", "stolen": "lost",
}
ROUTE_WORDS = {"reset", "forgot", "escalate", "policy", "report", "secure", "suspicious"}
ABSTENTION = "The approved knowledge base does not cover the procedure or policy you asked about."
CONTACT = "Contact the IT service desk for guidance."


def words(text):
    return [
        term for word in re.findall(r"[a-z0-9]+", text.lower())
        if (term := WORD_ALIASES.get(word, word)) not in STOP
    ]


class LocalEmbeddings(Embeddings):
    """Represent words and recognized aliases in a stable, normalized vector."""

    def embed_query(self, text):
        tokens = words(text) + [topic for topic, pattern in TOPICS.items() if pattern.search(text)]
        vector = [0.0] * 1024
        for token, count in Counter(tokens).items():
            bucket = int.from_bytes(hashlib.blake2s(token.encode(), digest_size=4).digest(), "little")
            vector[bucket % len(vector)] += 1 + math.log(count)
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


def vector_store(directory=None):
    return Chroma(
        collection_name="service_desk_local_v2",
        embedding_function=LocalEmbeddings(),
        persist_directory=str(directory if directory is not None else DB),
        collection_metadata={"hnsw:space": "cosine"},
    )


def get_metadata(text, key, default=""):
    match = re.search(rf"^{key}:[ \t]*(\S[^\r\n]*)$", text, re.M)
    return match[1].strip() if match else default


def read_units(path):
    if path.suffix.lower() == ".pdf":
        return [(page.extract_text() or "", number)
                for number, page in enumerate(PdfReader(path).pages, 1)]
    return [(path.read_text(encoding="utf-8-sig"), 0)]


def build_documents(path, splitter):
    units = read_units(path)
    raw = "\n".join(text for text, _ in units)
    updated = get_metadata(raw, "Updated")
    try:
        updated = date.fromisoformat(updated).isoformat()
    except ValueError:
        updated = ""
    common = {
        "source": path.name,
        "title": get_metadata(raw, "Title", path.stem),
        "updated": updated,
        "topic": get_metadata(raw, "Topic").lower(),
    }
    docs = []
    for text, page in units:
        sections = re.split(r"(?m)^Section:[ \t]*", text)
        if sections[0].strip():
            sections[0] = "Document\n" + sections[0]
        for section in filter(str.strip, sections):
            label, _, body = section.strip().partition("\n")
            conflict = get_metadata(body, "Conflict")
            group, _, value = conflict.partition("=")
            clean = re.sub(r"(?m)^(?:Title|Updated|Topic|Intent|Conflict):[^\n]*\n?", "", body)
            for chunk in splitter.split_text(clean.strip()):
                meta = {
                    **common,
                    "topic": get_metadata(body, "Topic", common["topic"]).lower(),
                    "section": label.strip(),
                    "intent": get_metadata(body, "Intent").lower(),
                    "conflict_group": group.strip() if value.strip() else "",
                    "conflict_value": value.strip(),
                    "page": page,
                    "passage": len(docs) + 1,
                }
                content = f"{common['title']}\n{meta['section']}\n\n{chunk}"
                identifier = hashlib.sha256(
                    json.dumps([meta, content], sort_keys=True).encode()
                ).hexdigest()
                docs.append(Document(id=identifier, page_content=content, metadata=meta))
    return docs


def ingest(store=None, directory=None):
    directory = KB if directory is None else Path(directory)
    store = vector_store() if store is None else store
    files = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in {".txt", ".pdf"})
    splitter = RecursiveCharacterTextSplitter(chunk_size=650, chunk_overlap=80)
    with INDEX_LOCK:
        # Prepare all input before mutating the index.
        prepared = {path.name: build_documents(path, splitter) for path in files}
        skipped = [name for name, docs in prepared.items() if not docs]
        existing = store.get(include=["metadatas"])
        by_source = defaultdict(set)
        for identifier, meta in zip(existing["ids"], existing["metadatas"]):
            by_source[meta["source"]].add(identifier)
        changed = 0
        removed = 0
        for source, docs in prepared.items():
            old_ids = by_source.pop(source, set())
            new_ids = {doc.id for doc in docs}
            additions = [doc for doc in docs if doc.id not in old_ids]
            if additions:
                store.add_documents(additions, ids=[doc.id for doc in additions])
            stale = old_ids - new_ids
            if stale:
                store.delete(ids=sorted(stale))
            changed += bool(additions or stale)
        for ids in by_source.values():
            store.delete(ids=sorted(ids))
            removed += 1
        count = len(store.get(include=[])["ids"])
    return {"files": len(files), "changed": changed, "removed": removed, "chunks": count, "skipped": skipped}


def find_topic(query):
    for topic, pattern in TOPICS.items():
        if pattern.search(query):
            return topic
    return ""


def classify(query, topic):
    if topic in {"phishing", "security incident"}:
        return "escalation advice", "security"
    if topic == "escalation":
        return "escalation advice", "escalation"
    if POLICY.search(query) or topic == "remote work":
        return "policy lookup", "policy"
    return "troubleshooting", "failure" if FAILURE.search(query) else "setup"


def resolve_followup(query, previous_topic):
    if previous_topic and FOLLOWUP.fullmatch(query) and not find_topic(query):
        return f"{previous_topic} {query}", previous_topic, True
    return query, find_topic(query), False


def query_terms(query, topic):
    text = TOPICS[topic].sub(" ", query) if topic else query
    return set(words(text)) - ROUTE_WORDS


def retrieve(store, query, topic, intent, followup=False, k=5):
    # Known topics come from the question. Unknown topics use term overlap.
    matches = store.similarity_search_with_score(query, k=16)
    if topic:
        scoped = store.similarity_search_with_score(query, k=12, filter={"topic": topic})
        scored = {doc.id: (doc, distance) for doc, distance in [*matches, *scoped]}
        matches = list(scored.values())
    terms = query_terms(query, topic)
    ranking_terms = set(words(query)) if intent == "security" else terms
    detail_terms = set(words(FAILURE.sub(" ", TOPICS[topic].sub(" ", query)))) - ROUTE_WORDS if topic else terms
    ranked = []
    for doc, distance in matches:
        meta = doc.metadata
        same_topic = bool(topic) and meta["topic"] == topic
        overlap = ranking_terms.intersection(words(doc.page_content))
        special = intent in {"security", "escalation"} and same_topic
        if meta["topic"] and topic and not same_topic:
            continue
        if topic == "security incident" and same_topic and not overlap:
            continue
        if not (special or (same_topic and (followup or not detail_terms or detail_terms & overlap))
                or (not same_topic and overlap and distance < 0.82)):
            continue
        rank = (4 * same_topic + 3 * (meta["intent"] == intent) + min(len(overlap), 4) * 0.4 - distance)
        ranked.append((rank, doc, distance))
    ranked.sort(key=lambda item: (-item[0], item[1].metadata["source"], item[1].metadata["passage"]))
    return [(doc, distance) for _, doc, distance in ranked[:k]]


def find_conflicts(store, found):
    conflicts = []
    blocked = set()
    groups = sorted({doc.metadata["conflict_group"] for doc, _ in found if doc.metadata["conflict_group"]})
    for group in groups:
        rows = store.get(where={"conflict_group": group}, include=["metadatas", "documents"])
        versions = {}
        for identifier, meta, content in zip(rows["ids"], rows["metadatas"], rows["documents"]):
            versions.setdefault((meta["source"], meta["conflict_value"]),
                                Document(id=identifier, metadata=meta, page_content=content))
        docs = sorted(versions.values(), key=lambda doc: (doc.metadata["updated"], doc.metadata["source"]), reverse=True)
        if len({doc.metadata["conflict_value"] for doc in docs}) < 2:
            continue
        newest = docs[0].metadata["updated"]
        winner = newest and all(doc.metadata["updated"] for doc in docs) and newest > docs[1].metadata["updated"]
        conflicting = {meta["source"] for meta in rows["metadatas"]}
        if winner:
            conflicting.discard(docs[0].metadata["source"])
        blocked.update(conflicting)
        alternatives = ". ".join(
            f"{doc.metadata['title']} ({doc.metadata['updated'] or 'undated'}) gives {doc.metadata['conflict_value']}"
            for doc in docs
        )
        decision = (f"Use {docs[0].metadata['title']}, the latest dated guide." if winner
                    else "Ask the IT service desk to confirm the active policy.")
        conflicts.append((f"{alternatives}. {decision}", docs, bool(winner)))
    return conflicts, blocked


def source_reference(doc):
    meta = doc.metadata
    page = f", PDF page {meta['page']}" if meta["page"] else ""
    return f"{meta['title']} ({meta['source']}) · {meta['section']}{page}, passage {meta['passage']}"


def passage_text(doc):
    return doc.page_content.split("\n\n", 1)[1]


def render_answer(body, next_step, references):
    citations = "\n".join(f"- {reference}" for reference in references) or "No sources cited."
    return f"**Answer**\n\n{body}\n\n**Next step**\n\n{next_step}\n\n**Sources used**\n\n{citations}"


def log_event(query, result, start):
    record = {
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "query_id": hmac.digest(LOG_KEY, query.encode(), "sha256").hex()[:20],
        "retrieved_document_ids": sorted({item["source"] for item in result["passages"]}),
        "retrieved_passage_ids": [item["id"] for item in result["passages"]],
        "category": result["category"],
        "response_status": result["status"],
        "response_mode": result["mode"],
        "response": result["answer"],
        "elapsed_seconds": round(time.perf_counter() - start, 4),
    }
    LOGS.mkdir(exist_ok=True)
    with INDEX_LOCK, (LOGS / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def answer(query, history=None, store=None, llm=None):
    start = time.perf_counter()
    previous = history[-1]["topic"] if history else ""
    resolved, topic, followup = resolve_followup(query, previous)
    category, intent = classify(resolved, topic)
    if followup and category == "troubleshooting":
        intent = "failure"
    store = vector_store() if store is None else store
    with INDEX_LOCK:
        found = retrieve(store, resolved, topic, intent, followup)
        preferred = [(doc, score) for doc, score in found if doc.metadata["intent"] == intent]
        conflicts, blocked = find_conflicts(store, preferred or found)

    consulted = {doc.id: (doc, score) for doc, score in found}
    for _, docs, _ in conflicts:
        for doc in docs:
            consulted.setdefault(doc.id, (doc, None))
    passages = [
        {"id": doc.id, "source": doc.metadata["source"], "reference": source_reference(doc),
         "distance": round(score, 3) if score is not None else None, "excerpt": passage_text(doc)}
        for doc, score in consulted.values()
    ]
    candidates = [doc for doc, _ in (preferred or found) if doc.metadata["source"] not in blocked]
    result = {
        "category": category, "topic": topic, "passages": passages, "sources": [],
        "mode": "local", "status": "abstained", "model_error": "",
    }
    conflict_docs = [doc for _, docs, _ in conflicts for doc in docs]
    conflict_text = ["**Policy conflict**", *(message for message, _, _ in conflicts)] if conflicts else []
    cited = []
    if candidates and all(winner for _, _, winner in conflicts):
        # Explicit routes are selected before the model. Gemini can select from
        # grounded passages in that route, and never supplies procedure text.
        selected = candidates[0]
        if llm is not None:
            try:
                selected = llm.select(resolved, category, candidates)
                result["mode"] = "gemini"
            except Exception as exc:
                result["mode"] = "local fallback"
                result["model_error"] = type(exc).__name__
        if selected is None:
            body, next_step = ABSTENTION, CONTACT
        else:
            body, marker, next_step = passage_text(selected).partition("\nNext step:")
            next_step = next_step.strip() if marker else CONTACT
            cited.append(selected)
            result["status"] = "answered"
    elif conflicts:
        body, next_step = "The guides disagree on the applicable instruction.", CONTACT
    else:
        body, next_step = ABSTENTION, CONTACT
    body = "\n\n".join([body.strip(), *conflict_text])
    cited = list({doc.id: doc for doc in [*cited, *conflict_docs]}.values())
    result["sources"] = sorted({doc.metadata["source"] for doc in cited})
    result["answer"] = render_answer(body, next_step, [source_reference(doc) for doc in cited])
    log_event(query, result, start)
    return result
