#!/usr/bin/env python3
"""Short sentences dense in words whose stress or vowel quality is easy to get wrong (minimal pairs, stress on an
unusual syllable, open / closed e and o), per European language: quick to generate, made to be listened to and
measured. Each sentence lists its focus words; `ipa` shows espeak-ng's reading of them (the target, with stress).

    PHONEMIZER_ESPEAK_LIBRARY=... python labs/phoneme_tts/stress_suite.py ipa [--lang it]
    python labs/phoneme_tts/stress_suite.py texts --out DIR [--langs it,es]   # a texts.json for fleurs_eval.py say

The texts.json items have no real recording ("real" is empty): score them with ASR and listening; the gap to a
real reading does not apply. Written for this repository.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# lang -> [(sentence, [focus words])]
SUITE = {
    "it": [
        ("I nemici predominano nelle valli, ma il capitano li ferma subito.",
         ["nemici", "predominano", "capitano", "subito"]),
        ("Ancora una volta il marinaio getta l'ancora, ma i principi non hanno principi.",
         ["ancora", "principi"]),
        ("Ho mangiato una pesca e poi sono andato a pesca con il telefono.",
         ["pesca", "telefono"]),
        ("In cantina le botte di vino hanno preso molte botte, e la colla cola sul tavolo.",
         ["botte", "colla", "cola"]),
        ("Il medico ha detto che l'utensile è utile, ma il circuito è difficile.",
         ["medico", "utensile", "utile", "circuito", "difficile"]),
        ("Perché il caffè è già pronto? Però la città è lontana.",
         ["perché", "caffè", "già", "però", "città"]),
    ],
    "es": [
        ("Yo termino el término que el profesor terminó ayer.", ["termino", "término", "terminó"]),
        ("El público leyó lo que el periódico publicó, y yo lo publico cada día.", ["público", "publicó", "publico"]),
        ("Mi papá come papa, y el árbol está junto al lápiz.", ["papá", "papa", "árbol", "lápiz"]),
        ("El médico práctico practicó la música en el océano.", ["médico", "práctico", "practicó", "música", "océano"]),
    ],
    "pt": [
        ("A minha avó e o meu avô moram perto da fábrica.", ["avó", "avô", "fábrica"]),
        ("A sábia sabia que o sabiá cantava no país.", ["sábia", "sabia", "sabiá", "país"]),
        ("O médico pôde ver que eu não pude sair.", ["médico", "pôde", "pude"]),
        ("A música e a lâmpada estão no último andar.", ["música", "lâmpada", "último"]),
    ],
    "fr": [
        ("L'élève préfère le thé à la fête de la forêt.", ["élève", "préfère", "fête", "forêt"]),
        ("Il est très près de la mer, mais la mère est derrière.", ["très", "près", "mère", "derrière"]),
        ("Je pense que les pêcheurs et les pécheurs sont là.", ["pêcheurs", "pécheurs"]),
    ],
    "de": [
        ("Er will den Wagen umfahren, nicht den Baum umfahren.", ["umfahren"]),
        ("Die Mütter hören, wie die Vögel über die Hügel fliegen.", ["Mütter", "hören", "Vögel", "Hügel"]),
        ("Das Restaurant am Bahnhof hat ein Problem mit der Musik.", ["Restaurant", "Bahnhof", "Problem", "Musik"]),
    ],
    "en": [
        ("They refuse to collect the refuse from the record shop where we record.", ["refuse", "record"]),
        ("I object to that object, and the present is not present.", ["object", "present"]),
        ("The photographer took a photograph of the photographic equipment.",
         ["photographer", "photograph", "photographic"]),
    ],
    "nl": [
        ("Ik voorkom dat het voorkomen van fouten weer voorkomt.", ["voorkom", "voorkomen", "voorkomt"]),
        ("De muziek in het restaurant was een probleem voor de politie.", ["muziek", "restaurant", "probleem", "politie"]),
    ],
    "ru": [
        ("Замок на двери старого замка совсем сломан.", ["замок", "замка"]),
        ("Мука для пирогов была настоящей мукой.", ["мука", "мукой"]),
        ("Он плачет, а она платит за дорогу домой.", ["плачет", "платит", "дорогу"]),
    ],
    "pl": [
        ("Gramatyka i matematyka to trudne przedmioty na uniwersytecie.", ["gramatyka", "matematyka", "uniwersytecie"]),
        ("Zrobilibyśmy to, gdybyście przyszli wcześniej.", ["zrobilibyśmy", "gdybyście"]),
    ],
    "cs": [
        ("Na náměstí stojí krásný dům s velkými okny.", ["náměstí", "krásný", "velkými"]),
        ("Strč prst skrz krk a čtvrt hodiny počkej.", ["strč", "prst", "krk", "čtvrt"]),
    ],
    "tr": [
        ("Ankara'ya gidiyoruz ama İstanbul daha güzel.", ["Ankara", "gidiyoruz", "İstanbul"]),
        ("Masada kitap var, ama okumadım.", ["masada", "okumadım"]),
    ],
}


def texts(langs: list) -> list:
    """fleurs_eval.py texts.json items for the suite (pure)."""
    out = []
    for lang in langs:
        for i, (s, _) in enumerate(SUITE.get(lang, [])):
            out.append({"lang": lang, "i": i, "text": s, "real": "", "focus": SUITE[lang][i][1]})
    return out


def main() -> None:  # pragma: no cover - espeak / files
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["ipa", "texts"])
    ap.add_argument("--lang", default=""); ap.add_argument("--langs", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.step == "ipa":
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from ipa_words import backend, phonemize_words
        for lang in ([a.lang] if a.lang else list(SUITE)):
            be = backend(lang)
            for s, focus in SUITE[lang]:
                print(lang, "|", s)
                print("    ", "  ".join(f"{w}={p}" for w, p in zip(focus, phonemize_words(be, focus, keep_stress=True))))
        return
    langs = a.langs.split(",") if a.langs else list(SUITE)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    items = texts(langs)
    (Path(a.out) / "texts.json").write_text(json.dumps(items, ensure_ascii=False, indent=1))
    print("STRESS_TEXTS", len(items), flush=True)


if __name__ == "__main__":
    main()
