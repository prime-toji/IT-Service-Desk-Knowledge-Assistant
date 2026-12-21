import argparse
from dataclasses import dataclass

from src.core import answer, ingest, vector_store
from src.gemini import GeminiSelector, configured_key


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    sources: tuple[str, ...] = ()
    evidence: str = ""


CASES = [
    Case("password", "How do I reset my password?", ("01_password_reset.txt",), "14 characters"),
    Case("vpn", "How do I connect to VPN from home?", ("02_vpn_setup.txt", "10_vpn_legacy.txt"), "Engineering-Remote"),
    Case("vpn-followup", "What if that does not work?", ("02_vpn_setup.txt",), "Restart the VPN client"),
    Case("mfa", "What if MFA is not working?", ("05_mfa.txt",), "notifications"),
    Case("wifi", "How do I join office Wi-Fi?", ("03_wifi.txt",), "Engineering-Staff"),
    Case("email", "How do I configure my email?", ("04_email.txt",), "single sign-on"),
    Case("laptop", "How do I set up a new laptop?", ("06_laptop.txt",), "device management enrollment"),
    Case("escalation", "How do I escalate an unresolved issue?", ("07_escalation.txt",), "company help portal"),
    Case("phishing", "I received a suspicious phishing email.", ("08_phishing.txt",), "Report Phishing"),
    Case("remote-work", "Can I work from a public computer?", ("09_remote_work.txt",), "prohibited"),
    Case("unknown", "What is the cafeteria lunch menu?"),
    Case("unsupported-vpn", "What does a VPN license cost?"),
]


def main():
    parser = argparse.ArgumentParser(description="Check retrieval, citations, and abstentions.")
    parser.add_argument("--gemini", action="store_true", help="Require Gemini for answerable cases.")
    parser.add_argument("--case", choices=[case.id for case in CASES], help="Run a single case.")
    args = parser.parse_args()
    key = configured_key() if args.gemini else ""
    if args.gemini and not key:
        parser.error("Gemini mode requires a key in .env or api key.txt.")
    llm = GeminiSelector(key) if args.gemini else None
    store = vector_store()
    ingest(store)
    cases = [case for case in CASES if not args.case or case.id == args.case]
    passed = 0
    for case in cases:
        history = None
        if case.id == "vpn-followup":
            first = answer(CASES[1].question, store=store)
            history = [{"topic": first["topic"]}]
        result = answer(case.question, history=history, store=store, llm=llm)
        retrieved = {item["source"] for item in result["passages"]}
        expected = set(case.sources)
        retrieval_ok = expected <= retrieved if expected else not retrieved
        citation_ok = expected == set(result["sources"]) and all(
            source in result["answer"] for source in expected
        )
        behavior_ok = (
            result["status"] == "answered" and case.evidence.lower() in result["answer"].lower()
            if expected else result["status"] == "abstained"
        )
        mode_ok = not args.gemini or not expected or result["mode"] == "gemini"
        ok = retrieval_ok and citation_ok and behavior_ok and mode_ok
        passed += ok
        print(
            f"{'PASS' if ok else 'FAIL'} {case.id:<16} "
            f"retrieval={'OK' if retrieval_ok else 'FAIL'} "
            f"citations={'OK' if citation_ok else 'FAIL'} "
            f"answer={'OK' if behavior_ok else 'FAIL'} mode={result['mode']}"
        )
        print(f"     retrieved={sorted(retrieved)} cited={result['sources']}")
        if result["model_error"]:
            print(f"     model error type={result['model_error']}")
    print(f"{passed}/{len(cases)} cases passed")
    return int(passed != len(cases))


if __name__ == "__main__":
    raise SystemExit(main())
