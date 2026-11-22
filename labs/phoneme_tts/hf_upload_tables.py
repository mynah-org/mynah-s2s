"""Copy other models' word tables and rules into a phoneme model repo, as a base for extending it to them.

    HF_TOKEN=... python labs/phoneme_tts/hf_upload_tables.py --repo ID --staging DIR --lexicon DIR --rules DIR --langs a,b --g2p a=x,b=y

Writes lexicon/<lang>.tsv and rules/<lang>.json for each language and a model-card section listing them as tables
only (the model was not trained on them) with the G2P their IPA comes from."""

import argparse
import re
import shutil
from pathlib import Path

SECTION = "## Tables of languages this model was not trained on"


def main():
    ap = argparse.ArgumentParser()
    for k in ("--repo", "--staging", "--lexicon", "--rules", "--langs", "--g2p", "--source"):
        ap.add_argument(k, required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    st = Path(a.staging)
    if st.exists():
        raise SystemExit(f"{st} exists")
    (st / "lexicon").mkdir(parents=True)
    (st / "rules").mkdir()
    langs = a.langs.split(",")
    g2p = dict(x.split("=") for x in a.g2p.split(","))
    for lang in langs:
        shutil.copy(Path(a.lexicon) / f"{lang}.tsv", st / "lexicon" / f"{lang}.tsv")
        shutil.copy(Path(a.rules) / f"{lang}.json", st / "rules" / f"{lang}.json")
    n = {lang: sum(1 for _ in open(st / "lexicon" / f"{lang}.tsv", encoding="utf-8")) for lang in langs}
    rows = "\n".join(f"| {lang} | {n[lang]} | {g2p.get(lang, '?')} |" for lang in langs)
    sec = f"""{SECTION}

`lexicon/` and `rules/` also hold the tables and letter-to-sound rules of {", ".join(langs)}, copied from
{a.source} (same format, same license), so the model can be extended to them later. This model was NOT trained on
these languages and the engine does not serve them with it. Their IPA follows the G2P below, which is not always
this model's convention (espeak-ng 1.51 with stress):

| lang | words | IPA from |
|---|---|---|
{rows}
"""
    from huggingface_hub import HfApi, hf_hub_download
    card = Path(hf_hub_download(a.repo, "README.md")).read_text(encoding="utf-8")
    if SECTION in card:
        card = re.sub(re.escape(SECTION) + r".*?(?=\n## |\Z)", sec.rstrip() + "\n", card, flags=re.S)
    else:
        card = card.rstrip() + "\n\n" + sec
    (st / "README.md").write_text(card, encoding="utf-8")
    print("EXTRA", langs, sum(n.values()), "words")
    print(sec)
    if a.dry_run:
        print("DRY_RUN")
        return
    info = HfApi().upload_folder(repo_id=a.repo, folder_path=str(st), path_in_repo="",
                                 commit_message=f"Add the word tables and rules of {', '.join(langs)} (tables only)")
    print("UPLOADED", a.repo, getattr(info, "oid", info))


if __name__ == "__main__":
    main()
