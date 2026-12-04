#!/usr/bin/env python3
"""Write the smoke-run config of a phoneme-input Pocket TTS for the trainer of the africa-tts repository (MIT code):
AfricaTTS's finetune_africa_ipa.yaml (Kyutai's new-language recipe: warm start from the English 24-layer model, a
fresh IPA text table) pointed at our local English checkpoint, our IPA manifests, small batches and few steps.

    python labs/phoneme_tts/smoke_config.py --repo AFRICA_TTS_REPO --weights ENGLISH_24L.safetensors \
        --train train_ipa.jsonl --valid valid_ipa.jsonl --tokenizer ipa_sp4000.json --n-bins 4000 \
        --lang it[,es] --out-dir DIR [--steps 400] [--batch 16] [--every N]

Writes <out-dir>/model.yaml (pocket-tts's english_2026-09_24l config with a local weights path) and
<out-dir>/smoke.yaml; also <out-dir>/samples.json with the sample sentences in the language and in IPA, for the
evaluation (eval_samples.py).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SAMPLES = {
    "it": ["Buongiorno, vorrei prenotare un tavolo per quattro persone.",
           "Il treno per Milano parte alle otto e mezza.",
           "Grazie mille, arrivederci e buona giornata."],
    "es": ["Buenos días, quisiera reservar una mesa para cuatro personas.",
           "El tren para Madrid sale a las ocho y media.",
           "Muchas gracias, adiós y buen día."],
    "fr": ["Bonjour, je voudrais réserver une table pour quatre personnes.",
           "Le train pour Paris part à huit heures et demie.",
           "Merci beaucoup, au revoir et bonne journée."],
    "en": ["Good morning, I would like to book a table for four people.",
           "The train to London leaves at half past eight.",
           "Thank you very much, goodbye and have a nice day."],
    "nl": ["Goedemorgen, ik wil graag een tafel voor vier personen reserveren.",
           "De trein naar Amsterdam vertrekt om half negen.",
           "Hartelijk dank, tot ziens en een fijne dag."],
    "pt": ["Bom dia, gostaria de reservar uma mesa para quatro pessoas.",
           "O comboio para Lisboa parte às oito e meia.",
           "Muito obrigado, adeus e bom dia."],
    "pl": ["Dzień dobry, chciałbym zarezerwować stolik dla czterech osób.",
           "Pociąg do Warszawy odjeżdża o wpół do dziewiątej.",
           "Dziękuję bardzo, do widzenia i miłego dnia."],
    "sw": ["Habari za asubuhi, ningependa kuweka meza kwa watu wanne.",
           "Treni ya kwenda Nairobi inaondoka saa mbili na nusu.",
           "Asante sana, kwaheri na siku njema."],
    "de": ["Guten Tag, ich möchte einen Tisch für vier Personen reservieren.",
           "Der Zug nach Berlin fährt um halb neun.",
           "Vielen Dank, auf Wiedersehen und einen schönen Tag."],
}


def main() -> None:  # pragma: no cover - files
    import yaml
    import pocket_tts
    from ipa_words import to_ipa
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True); ap.add_argument("--weights", required=True)
    ap.add_argument("--train", required=True); ap.add_argument("--valid", required=True)
    ap.add_argument("--tokenizer", required=True); ap.add_argument("--n-bins", type=int, default=4000)
    ap.add_argument("--lang", default="it", help="sample language(s): it, or it,es"); ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=400); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--g2p", default="espeak", choices=["espeak", "africa-g2p", "rules"])
    ap.add_argument("--g2p-tables", default="v1", choices=["v1", "v2"], help="rule-table version of --g2p rules")
    ap.add_argument("--keep-stress", action="store_true", help="sample sentences with word stress (ˈ ˌ) kept")
    ap.add_argument("--lr", type=float, default=0.0, help="override the recipe's learning rate (e.g. 5e-5 to polish)")
    ap.add_argument("--every", type=int, default=0, help="valid / checkpoint / sample period (default steps / 2)")
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    base = Path(pocket_tts.__file__).parent / "config" / "english_2026-09_24l.yaml"
    m = yaml.safe_load(base.read_text())
    m["weights_path"] = a.weights
    m["capitalize_first_letter"] = False
    (out / "model.yaml").write_text(yaml.safe_dump(m, sort_keys=False))
    c = yaml.safe_load((Path(a.repo) / "training/configs/finetune_africa_ipa.yaml").read_text())
    c["model_config"] = str(out / "model.yaml")
    c["model_overrides"]["flow_lm.lookup_table.tokenizer_path"] = a.tokenizer
    c["model_overrides"]["flow_lm.lookup_table.n_bins"] = a.n_bins
    c["data"].update(train_jsonl=a.train, valid_jsonl=a.valid, loader_procs=2, num_bucket_batches=2)
    every = a.every or max(50, a.steps // 2)
    if a.lr:
        c["optim"]["lr"] = a.lr
    c.update(run_dir=str(out / "run"), batch_size=a.batch, grad_accum_steps=1, max_steps=a.steps,
             valid_freq=every, num_valid_batches=5, ckpt_freq=every, sample_freq=every, early_stop_patience=0,
             compile=False)
    langs = [x for x in a.lang.split(",") if x]          # several: the samples of each language, in turn
    pairs = [(s, lang) for lang in langs for s in SAMPLES[lang]]
    sents = [s for s, _ in pairs]
    ipa = [to_ipa(s, lang, keep_stress=a.keep_stress, g2p=a.g2p, g2p_tables=a.g2p_tables) for s, lang in pairs]
    c["sample_sentences"] = ipa
    (out / "smoke.yaml").write_text(yaml.safe_dump(c, sort_keys=False, allow_unicode=True))
    (out / "samples.json").write_text(json.dumps({"lang": a.lang, "langs": [lg for _, lg in pairs], "text": sents, "ipa": ipa}, ensure_ascii=False,
                                                 indent=1))
    print("SMOKE_CONFIG", out / "smoke.yaml", ipa, flush=True)


if __name__ == "__main__":
    main()
