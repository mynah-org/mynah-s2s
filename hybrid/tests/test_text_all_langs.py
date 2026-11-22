"""Numbers, dates, times, prices, units and codes in EVERY engine language (pure, no model): the normaliser, its
CLDR number rules against ICU, the chunker, the phoneme frontend and the spoken numbers of tool arguments.

These fail fast when a language loses a feature: a digit reaching a talker, a token dropped, a sentence cut inside a
number, a spoken quantity not turned into digits."""
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import pytest  # noqa: E402

from hybrid.text import rbnf  # noqa: E402
from hybrid.text.chunker import Chunker, speech_text  # noqa: E402
from hybrid.text.normalize import LANGS, normalize, number_words  # noqa: E402
from hybrid.text.spoken_numbers import normalize_args, spoken_number  # noqa: E402

EU = "it en fr de es pt nl ko tr ja cs hi pl ru et".split()          # hybrid-multi (delta: 15, phonemes: 14)
AFRICA = "sw sn lg zu xh ha ig yo rw am".split()                    # hybrid-african (AfricaTTS: 10, phonemes: 7)
ALL = EU + AFRICA
GOLDEN = Path(__file__).parent / "data" / "rbnf_golden.tsv"

# one mixed sentence per language: every format a reply may carry (the words around them are kept)
MIXED = ("Ordine AB-1234: 3 pizze a 12,50 € il 22/11/2026 alle 20:30, sconto 15%, tel +254 712 345 678, "
         "1.526.122 punti, -5°C, 2,5 kg, 3 km, KSh 500, ₦2,000, R150, 10pm, 2026-11-22, 22 Nov, 1000000000 volte, "
         "scrivi a info@shop.example.com o www.shop.example.com 🙂 & co")
KEPT = ["Ordine", "pizze", "sconto", "tel", "punti", "volte", "scrivi", "info", "shop", "example", "co"]
RAW = re.compile(r"[0-9€$£%°₦@&+#]|KSh|\bR\d|🙂")

# natural sentences, spoken form checked by reading (CLDR words; the African patterns are ours, unverified)
NATURAL = [
    ('de', 'Ihre Bestellung AB-1234 kostet 49,90 € und kommt am 22. November um 14:30 Uhr, bei -3 °C.',
     'Ihre Bestellung a be eins zwei drei vier kostet neunundvierzig Euro neunzig und kommt am zweiundzwanzigste November um vierzehn Uhr dreißig, bei minus drei Grad Celsius.'),
    ('es', 'Su pedido de 3 pizzas cuesta 12,50 € y llega el 22/11/2026 a las 21:15.',
     'Su pedido de tres pizzas cuesta doce euros cincuenta y llega el veintidós de noviembre de dos mil veintiséis a las veintiuna y quince.'),
    ('pt', 'O pedido custa 1.250,00 € e chega às 9.30, com 15% de desconto.',
     'O pedido custa mil duzentos e cinquenta Euros e chega às nove e trinta, com quinze por cento de desconto.'),
    ('nl', 'De bestelling kost € 7,50 en komt om 18:45 op 3 december.',
     'De bestelling kost zeven euro vijftig en komt om achttien uur vijfenveertig op drie december.'),
    ('pl', 'Zamówienie kosztuje 250 zł, dostawa 5 km, 22.11.2026 o 10:00.',
     'Zamówienie kosztuje dwieście pięćdziesiąt złotych polskich, dostawa pięć kilometrów, dwadzieścia dwa listopada dwa tysiące dwadzieścia sześć o dziesięć.'),
    ('cs', 'Objednávka stojí 1 200 Kč a přijede 5. 12. ve 13:20.',
     'Objednávka stojí tisíc dvě stě českých korun a přijede pět prosince ve třináct dvacet.'),
    ('ru', 'Заказ стоит 1 500 ₽, доставка 2,5 км, 22 ноября в 19:00.',
     'Заказ стоит одна тысяча пятьсот российских рублей, доставка два запятая пять километра, двадцать второе ноября в девятнадцать часов.'),
    ('tr', "Sipariş 350 ₺ tutuyor, saat 20:30'da gelecek.",
     "Sipariş üç yüz elli Türk lirası tutuyor, saat yirmi otuz'da gelecek."),
    ('et', 'Tellimus maksab 19,99 € ja jõuab kell 12:15.',
     'Tellimus maksab üheksateist eurot üheksakümmend üheksa ja jõuab kell kaksteist viisteist.'),
    ('hi', 'आपका ऑर्डर ₹1,250 का है और 22/11/2026 को 6:30 बजे आएगा।',
     'आपका ऑर्डर एक हज़ार दो सौ पचास भारतीय रुपए का है और बाईस नवंबर दो हज़ार छब्बीस को छह बजकर तीस मिनट आएगा।'),
    ('ko', '주문 금액은 ₩25,000이고 11월 22일 18:30에 도착합니다.',
     '주문 금액은 이만 오천 대한민국 원이고 십일월 이십이일 열여덟시 삼십분에 도착합니다.'),
    ('ja', 'ご注文は3,500円で、22日の18:30に届きます。',
     'ご注文は三千五百円で、二十二日の十八時三十分に届きます。'),
    ('sw', 'Agizo lako ni KSh 1,500 na litafika tarehe 22/11/2026 saa 10:30.',
     'Agizo lako ni shilingi elfu moja, mia tano na litafika tarehe ishirini na mbili Novemba elfu mbili, ishirini na sita saa nne na nusu.'),
    ('ha', 'Odar ku ta ₦2,500 za ta iso ranar 22/11/2026 da 14:00.',
     'Odar ku ta Naira dubu biyu da ɗari biyar za ta iso ranar ashirin da biyu ga Nuwamba dubu biyu da ashirin da shida da ƙarfe goma sha huɗu.'),
    ('yo', 'Ọjà rẹ jẹ́ ₦3,000, yóò dé ní 22/11 ní 10:00.',
     'Ọjà rẹ jẹ́ náírà ẹgbẹ̀rún mẹ́ta, yóò dé ní ogún ó lé èjì Oṣù Bélú ní aago ẹ̀wá.'),
    ('zu', 'I-oda yakho ingu-R150 futhi izofika ngo-16:45.',
     'I-oda yakho ingu-amarandi ikhulu na amashumi amahlanu futhi izofika ngo ishumi nesithupha nemizuzu engu amashumi amane nanhlanu.'),
    ('xh', 'I-odolo yakho yi-R250, iya kufika nge-11:30.',
     'I-odolo yakho yi-iirandi amakhulu amabini na amashumi amahlanu, iya kufika ngentsimbi ishumi nanye nemizuzu amashumi amathathu.'),
    ('am', 'ትዕዛዝዎ 250 ብር ነው፤ በ22/11/2026 በ10:30 ይደርሳል።',
     'ትዕዛዝዎ ሁለት መቶ ሃምሳ ብር ነው፤ በኖቬምበር ሃያ ሁለት ሁለት ሺህ ሃያ ስድስት በአራት ሰዓት ከሰላሳ ደቂቃ ይደርሳል።'),
    ('lg', 'Oda yo ya USh 50,000 era ejja kutuuka ku 22/11 ku ssaawa 10:00.',
     'Oda yo ya silingi enkumi ataano era ejja kutuuka ku abiri na bbiri Novemba ku ssaawa nnya.'),
    ('rw', 'Ibyo watumije ni RWF 5,000 bizagera 22/11/2026 saa 15:00.',
     'Ibyo watumije ni amafaranga ibihumbi bitanu bizagera makumyabiri na kabiri Ugushyingo ibihumbi bibiri na makumyabiri na gatandatu saa icyenda.'),
    ('ig', "Ihe ị zụrụ bụ ₦4,500, ọ ga-abịa na 22/11 n'elekere 9:00.",
     "Ihe ị zụrụ bụ naịra puku anọ na narị ise, ọ ga-abịa na iri abụọ na abụọ Novemba n'elekere itoolu."),
    ('sn', 'Odha yako ndeye $20, ichasvika 22/11 na 12:30.',
     'Odha yako ndeye madhora makumi maviri, ichasvika makumi maviri nepiri Mbudzi na nguva gumi nepiri nemaminitsi makumi matatu.')
]


def test_every_profile_language_has_a_normaliser_and_number_rules():
    assert set(ALL) <= set(LANGS), sorted(set(ALL) - set(LANGS))
    for lang in ALL:
        assert rbnf.has(lang, "numbering"), lang
        assert number_words(21, lang) and not any(c.isdigit() for c in number_words(1999, lang)), lang


def test_rbnf_matches_icu():
    bad = []
    for line in GOLDEN.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        lang, rs, n, want = line.split("\t")
        got = rbnf.spell_with(int(n), lang, rs)
        if got != want:
            bad.append((lang, rs, n, want, got))
    assert not bad, bad[:10]


@pytest.mark.parametrize("lang", ALL)
def test_mixed_sentence_leaves_no_digit_or_symbol_and_keeps_every_word(lang):
    out = normalize(MIXED, lang)
    assert not RAW.search(out), (lang, RAW.findall(out), out)
    for w in KEPT:
        assert w in out, (lang, w, out)


@pytest.mark.parametrize("lang,src,want", NATURAL)
def test_natural_sentences(lang, src, want):
    assert normalize(src, lang) == want


@pytest.mark.parametrize("lang", ALL)
def test_large_numbers_and_decimals(lang):
    for n in (0, 7, 21, 99, 100, 101, 1000, 2026, 10000, 123456, 1000000, 1000526122):
        w = number_words(n, lang)
        assert w and not re.search(r"\d", w), (lang, n, w)
    out = normalize("1.000.526.122,52", lang) if lang not in ("en", "hi", "ja", "ko", "sw", "am", "ha", "ig", "yo",
                                                               "zu", "xh", "sn", "lg") else \
        normalize("1,000,526,122.52", lang)
    assert not re.search(r"\d", out) and (len(out.split()) >= 4 or lang == "ja"), (lang, out)


def test_number_words_spot_checks():
    assert number_words(1000526122, "it") == "un miliardo cinquecentoventiseimilacentoventidue"
    assert number_words(21, "de") == "einundzwanzig" and number_words(1999, "de") == "eintausendneunhundertneunundneunzig"
    assert number_words(5000, "pl") == "pięć tysięcy" and number_words(2000, "ru") == "две тысячи"
    assert number_words(1526122, "hi") == "पन्द्रह लाख छब्बीस हज़ार एक सौ बाईस"
    assert number_words(21, "sw") == "ishirini na moja" and number_words(20, "am") == "ሃያ"
    assert number_words(1200, "cs") == "tisíc dvě stě"
    assert number_words(-42, "de") == "minus zweiundvierzig"


@pytest.mark.parametrize("lang", ALL)
def test_chunker_segments_are_speech_without_digits(lang):
    c = Chunker(lang, max_chars=60)
    segs = c.feed(MIXED + ". " + MIXED + ".") + c.flush()
    assert len(segs) >= 2
    for raw, spoken in segs:
        assert not RAW.search(spoken), (lang, raw, spoken)


def test_chunker_never_cuts_inside_a_number_or_after_an_abbreviation():
    c = Chunker("it", max_chars=30)
    segs = [r for r, _ in c.feed("Il totale è 1499,90 euro per 10 000 pezzi, consegna gratuita entro domani sera") +
            c.flush()]
    assert not any(r.endswith(("1499,", "10")) for r in segs), segs
    assert any("1499,90 euro" in r for r in segs) and any("10 000 pezzi" in r for r in segs), segs
    c = Chunker("de")
    segs = [r for r, _ in c.feed("Wir sehen uns am 22. November, z.B. mit Dr. Meier. Gut! ") + c.flush()]
    assert segs == ["Wir sehen uns am 22. November, z.B. mit Dr. Meier.", "Gut!"], segs


@pytest.mark.parametrize("lang,text,n", [("ja", "今日は晴れです。明日は雨でしょう。ありがとう", 3),
                                         ("am", "ሰላም ነው። እንዴት ነህ? ደህና ነኝ።", 3), ("hi", "नमस्ते। आप कैसे हैं?", 2),
                                         ("ko", "안녕하세요. 주문하시겠어요?", 2)])
def test_chunker_sentence_marks_of_every_script(lang, text, n):
    c = Chunker(lang)
    assert len(c.feed(text) + c.flush()) == n


def test_chunker_cuts_text_without_spaces():
    c = Chunker("ja", max_chars=50)
    segs = c.feed("あ" * 170) + c.flush()
    assert len(segs) == 4 and all(len(r) <= 50 for r, _ in segs)


@pytest.mark.parametrize("lang,value,want", [
    ("it", "uno zero uno due uno", "10121"), ("en", "X Y Z one two three", "XYZ123"), ("fr", "sept cinq zéro un un", "75011"),
    ("de", "eins null eins zwei eins", "10121"), ("es", "uno cero uno dos uno", "10121"),
    ("pt", "um zero um dois um", "10121"), ("nl", "een nul een twee een", "10121"),
    ("pl", "jeden zero jeden dwa jeden", "10121"), ("ru", "один ноль один два один", "10121"),
    ("tr", "bir sıfır bir iki bir", "10121"), ("cs", "jedna nula jedna dva jedna", "10121"),
    ("sw", "moja sifuri moja mbili moja", "10121"), ("ha", "ɗaya sifili ɗaya biyu ɗaya", "10121"),
    ("yo", "ọ̀kan òdo ọ̀kan èjì ọ̀kan", "10121"), ("zu", "kunye iqanda kunye kubili kunye", "10121"),
    ("rw", "rimwe zeru rimwe kabiri rimwe", "10121"), ("am", "አንድ ዜሮ አንድ ሁለት አንድ", "10121"),
])
def test_spoken_codes_in_tool_arguments(lang, value, want):
    assert normalize_args({"postcode": value}, lang) == {"postcode": want}


@pytest.mark.parametrize("lang,value,want", [
    ("en", "four", "4"), ("en", "twenty three", "23"), ("it", "ventitré", "23"), ("de", "dreiundzwanzig", "23"),
    ("es", "veintitrés", "23"), ("fr", "vingt-trois", "23"), ("ru", "двадцать три", "23"), ("pl", "dwadzieścia trzy", "23"),
    ("sw", "ishirini na tatu", "23"), ("ha", "ashirin da uku", "23"), ("zu", "amashumi amabili nantathu", "23"),
    ("rw", "makumyabiri na gatatu", "23"), ("am", "ሃያ ሶስት", "23"), ("hi", "तेईस", "23"), ("ko", "이십삼", "23"),
])
def test_spoken_quantities_in_tool_arguments(lang, value, want):
    assert normalize_args({"people": value}, lang) == {"people": want}
    assert spoken_number(value, lang) == int(want)


def test_words_that_are_not_numbers_stay():
    assert normalize_args({"note": "ein Tisch für zwei"}, "de") == {"note": "ein Tisch für zwei"}
    assert normalize_args({"note": "un tavolo per due"}, "it") == {"note": "un tavolo per due"}
    assert normalize_args({"people": "a few"}, "en") == {"people": "a few"}


def test_phoneme_frontend_reads_normalised_text_without_dropping_words():
    from hybrid.tts.phonemes.frontend import LexiconG2P, words_of
    spoken = normalize("Il totale è 1.526.122 punti, il 22/11 alle 20:30.", "it")
    words = words_of(spoken)
    table = {w.lower(): "x" + w.lower() for w in words if w.lower() not in ("cinquecentoventiseimilacentoventidue",)}
    table.update({"cinquecento": "a", "ventisei": "b", "mila": "c", "cento": "d", "ventidue": "e"})
    g = LexiconG2P(table)
    ipa = g.phonemize(words)
    assert all(ipa) and g.oov == 0, list(zip(words, ipa))   # the compound number word read from its parts


def test_phoneme_manifest_language_check_is_fatal():
    from hybrid.tts.phonemes.server import check_manifest
    check_manifest(["it", "de"], ["it", "de", "fr"])
    check_manifest(["it"], None)
    with pytest.raises(ValueError, match="xh"):
        check_manifest(["sw", "xh"], ["sw", "zu"])


def engine_languages() -> dict:
    """Every language some part of the engine knows, by the registry that names it (pure)."""
    from hybrid import langs
    from hybrid.tts.africatts import langs as africa
    from hybrid.tts.phonemes.frontend import PROFILES
    out = {"langs.BUILTIN": set(langs.BUILTIN), "phonemes-eu": set(PROFILES["eu"]),
           "phonemes-africa": set(PROFILES["africa"]), "africatts": set(africa.MAP), "profiles": set(ALL)}
    return out


def test_no_engine_language_without_text_support():
    """A language added to any registry (session languages, a phoneme model, AfricaTTS, a profile) must come with
    its number rules, locale data, tool-argument numbers and hand-written spoken patterns: this fails until it does
    (hybrid/text/data, hybrid/text/locales.py SPEC; docs/hybrid-multi-languages.md)."""
    from hybrid.text import locales, normalize as N
    from hybrid.text import spoken_numbers as SN
    missing = {}
    for reg, codes in engine_languages().items():
        for c in sorted(codes):
            why = []
            if c not in N.LANGS:
                why.append("no number rules (hybrid/text/data/numbers)")
            if not N.locale(c).get("months"):
                why.append("no locale data (hybrid/text/data/locale)")
            if c not in N.HAND and c not in locales.SPEC:
                why.append("generic spoken patterns only (add it to hybrid/text/locales.py SPEC)")
            if c in N.LANGS and not SN._table(c):
                why.append("no spoken-number table")
            if why:
                missing[f"{reg}:{c}"] = why
    assert not missing, missing


def test_every_cldr_language_has_a_working_normaliser():
    """Not served today, ready tomorrow: every language with number rules leaves no digit or symbol behind."""
    assert len(LANGS) >= 80
    bad = [lang for lang in LANGS if RAW.search(normalize(MIXED, lang))]
    assert not bad, bad


def test_any_language_code_is_spoken_own_or_borrowed():
    """Every CLDR locale and every code AfricaTTS / OmniVoice can serve gets numbers: its own rules, or the words of
    its region's official language (marked "borrowed"); ISO 639-3 codes are read as their CLDR codes."""
    import json
    from hybrid.text.normalize import _borrow_table, covered, resolve
    t = _borrow_table()
    assert len(covered()) >= 1500
    assert resolve("swa") == ("sw", "own") and resolve("lug") == ("lg", "own") and resolve("kin") == ("rw", "own")
    assert resolve("wo") == ("fr", "borrowed") and resolve("om") == ("am", "borrowed") and resolve("ln")[0] == "fr"
    assert resolve("xyz") is None
    for comp, codes in t["known"].items():
        lost = [c for c in codes if not resolve(c)]
        assert len(lost) <= 0.02 * len(codes), (comp, len(lost), lost[:20])
    out = normalize("Le 22/11/2026 à 10:30, 1 500 F CFA.", "wo")
    assert not RAW.search(out) and "vingt-deux novembre" in out, out
    assert json.dumps(t["borrow"]["wo"]) and normalize_args({"people": "deux"}, "wo") == {"people": "2"}


# --- what a weak TTS needs beyond numbers: dimensions, ranges, fractions, Roman numerals, acronyms, abbreviations,
# clean-up, a tenant's pronunciations ---------------------------------------------------------------------------
STORE = ("Il divano 200x90 cm costa 10-12 €, aperti lun-ven 9:00-17:00, ecc. Ordine n. 5, 1/2 kg, 2 1/2 l, "
         "Carlo III nel XX secolo, USA e PIN, tel. 555-1234, 60 × 40 × 30 cm, 3-5 giorni!!! (offerta)")
STORE_RAW = re.compile(r"[0-9€$%#°×/]|!!|\(")


@pytest.mark.parametrize("lang", ALL)
def test_store_sentence_leaves_no_digit_or_symbol(lang):
    out = normalize(STORE, lang)
    assert not STORE_RAW.search(out), (lang, STORE_RAW.findall(out), out)


@pytest.mark.parametrize("lang", ALL)
def test_every_served_language_has_its_helper_words(lang):
    from hybrid.text import lexis
    assert lang in lexis.LETTERS and len(lexis.LETTERS[lang]) == 26, lang
    assert lang in lexis.RANGE and lang in lexis.BY and lang in lexis.NUMBER, lang


@pytest.mark.parametrize("lang,src,want", [
    ("it", "200x90 cm", "duecento per novanta centimetri"),
    ("en", "60 × 40 × 30 cm", "sixty by forty by thirty centimeters"),
    ("de", "200x90 cm", "zweihundert mal neunzig Zentimeter"),
    ("it", "10-12 €", "da dieci a dodici euro"),
    ("it", "aperti 9:00-17:00", "aperti dalle nove alle diciassette"),
    ("it", "lun-ven", "da lunedì a venerdì"),
    ("en", "Mon-Fri", "Monday to Friday"),
    ("de", "10-12 €", "zehn bis zwölf Euro"),
    ("en", "call 555-1234", "call five five five, one two three four"),
    ("it", "1/2 kg", "un mezzo chilogrammo"),
    ("en", "2 1/2 cups", "two and a half cups"),
    ("it", "il 1/2", "il primo febbraio"),                  # a date when no unit follows
    ("fr", "¾ de litre", "trois quarts de litre"),
    ("it", "Carlo III", "Carlo terzo"),
    ("en", "Charles III", "Charles the third"),
    ("fr", "Louis XIV au XXe siècle", "Louis quatorze au vingtième siècle"),
    ("it", "nel XX secolo", "nel ventesimo secolo"),
    ("ru", "Пётр I", "Пётр первый"),
    ("en", "Then I went", "Then I went"),                  # the pronoun, not a numeral
    ("en", "USA", "you ess ay"),
    ("en", "NATO", "nato"),
    ("it", "IVA e PIN", "iva e pin"),
    ("it", "codice SKU", "codice esse kappa u"),
    ("de", "z.B. Nr. 5, usw. Danke.", "zum Beispiel Nummer fünf, und so weiter. Danke."),
    ("it", "Il Sig. Rossi, ecc. Grazie.", "Il signor Rossi, eccetera. Grazie."),
    ("it", "Ordine n. 5", "Ordine numero cinque"),
    ("en", "order #12", "order number twelve"),
    ("it", "Bene!!! Davvero?!", "Bene! Davvero?"),
    ("it", "“Ciao” disse", '"Ciao" disse'),
    ("it", "Mynah (il negozio) apre", "Mynah, il negozio, apre"),
    ("it", "Сiao", "Ciao"),                                 # a Cyrillic С in a Latin word
    ("it", "ATTENZIONE OFFERTA LIMITATA oggi", "attenzione offerta limitata oggi"),
])
def test_helper_rewrites(lang, src, want):
    assert normalize(src, lang) == want


def test_respell_comes_first_and_loads_from_a_table(tmp_path):
    from hybrid.text.normalize import load_respell, set_respell
    try:
        f = tmp_path / "respell.tsv"
        f.write_text("# lang\twritten\tspoken\n*\tMynah\tMaina\nit\tKALLAX\tkallaks\n", encoding="utf-8")
        assert load_respell(f) == {"*": {"Mynah": "Maina"}, "it": {"KALLAX": "kallaks"}}
        assert normalize("Benvenuti da Mynah, il KALLAX 2x4", "it") == "Benvenuti da Maina, il kallaks due per quattro"
        assert normalize("Welcome to Mynah", "en") == "Welcome to Maina"
        assert normalize("KALLAX", "en") == "kallax"           # the Italian override is not the English one
    finally:
        set_respell({})


def test_codes_use_the_language_letter_names():
    assert normalize("AB-1234", "it") == "a bi uno due tre quattro"
    assert normalize("AB-1234", "sw") == "ei bi moja mbili tatu nne"
    assert normalize("AB-1234", "ru") == "а бэ один два три четыре"


def test_e2e_samples_new_folder_names_with_the_old_ones_as_fallback():
    import importlib.util
    spec = importlib.util.spec_from_file_location("fetch", Path(__file__).parents[1] / "scripts" / "fetch_e2e_samples.py")
    F = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(F)
    assert F.folders("all") == ["hybrid-multi", "hybrid-african"]
    assert F.folders("all", ["frankenstein-v2/a", "frankenstein-v3-african/b"]) == ["frankenstein-v2", "frankenstein-v3-african"]
    assert F.folders("v3", ["hybrid-african/x", "frankenstein-v3-african/x"]) == ["hybrid-african"]
