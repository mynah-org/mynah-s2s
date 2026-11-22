"""Upload learned letter-to-sound rules to a phoneme model repo: rules/<lang>.json + a model-card section.

    HF_TOKEN=... python labs/phoneme_tts/hf_upload_rules.py --repo ID --staging DIR --src DIR[:lang,lang] ... [--dry-run]

Each --src is a training output folder (labs/phoneme_tts/train_context_g2p.py --out); ``:langs`` takes only those
languages from it (a later --src wins). The card section is replaced if it is there already."""

import argparse
import json
import re
import shutil
from pathlib import Path

SECTION = "## Letter-to-sound rules (`rules/`)"


def card_section(evals: dict) -> str:
    rows = "\n".join(f"| {l} | {e['word_acc_no_stress']:.3f} | {e['word_acc']:.3f} | {e['per']:.3f} | {e['test']} |"
                     for l, e in sorted(evals.items(), key=lambda x: -x[1]["word_acc_no_stress"]))
    return f"""{SECTION}

`rules/<lang>.json` are letter-to-sound rules learned from `lexicon/<lang>.tsv` (hybrid/tts/phonemes/context_g2p.py,
labs/phoneme_tts/train_context_g2p.py in the engine repository): the letters are aligned with the phones of every
table word, and for each letter the phones it gives in up to three letters of context on each side are kept, with
the stressed vowel predicted from the word ending (only for tables with word stress). The engine reads them for the
words a table lacks (names, new words), before the English table and the letters. Derived from the tables, same
license (CC-BY-SA-4.0).

Words held out of training (2%), read by rules trained on the rest:

| lang | words exact (no stress) | words exact (with stress) | phone error rate | held-out words |
|---|---|---|---|---|
{rows}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--staging", required=True)
    ap.add_argument("--src", action="append", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    st = Path(a.staging)
    if st.exists():
        raise SystemExit(f"{st} exists")
    (st / "rules").mkdir(parents=True)
    evals = {}
    for spec in a.src:
        d, _, langs = spec.partition(":")
        want = set(x for x in langs.split(",") if x)
        for p in sorted(Path(d, "rules").glob("*.json")):
            if want and p.stem not in want:
                continue
            m = json.loads(p.read_text(encoding="utf-8"))
            evals[p.stem] = m["eval"]
            shutil.copy(p, st / "rules" / p.name)
    print("RULES", sorted(evals), sum(f.stat().st_size for f in (st / "rules").glob("*.json")) // 1024, "KB")
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    card = Path(hf_hub_download(a.repo, "README.md")).read_text(encoding="utf-8")
    sec = card_section(evals)
    if SECTION in card:
        card = re.sub(re.escape(SECTION) + r".*?(?=\n## |\Z)", sec.rstrip() + "\n", card, flags=re.S)
    else:
        card = card.rstrip() + "\n\n" + sec
    (st / "README.md").write_text(card, encoding="utf-8")
    print(sec)
    if a.dry_run:
        print("DRY_RUN")
        return
    info = api.upload_folder(repo_id=a.repo, folder_path=str(st), path_in_repo="",
                             commit_message="Add letter-to-sound rules learned from the word tables")
    print("UPLOADED", a.repo, getattr(info, "oid", info))


if __name__ == "__main__":
    main()
