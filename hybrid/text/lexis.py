"""Per-language words the normaliser needs beyond numbers: letter names, abbreviations, fractions, the words of
ranges and dimensions, century words. Hand-written; ``VERIFIED`` names the languages a native speaker has not
checked yet (the server's start report lists them).

LETTERS   the Latin letters as said in the language ("a bi ci" in Italian; the English names, in the language's own
          spelling, where speakers read Latin letters the English way: Hindi, Korean, Japanese, most African
          languages)
ABBR      abbreviation -> words (case-sensitive keys, the dot included)
FRACTIONS "1/2" -> words, the common ones
RANGE     "{a} {b}" pattern of a numeric range ("da {a} a {b}"); TIME_RANGE the same for times ("dalle {a} alle {b}")
BY        the word of a dimension ("200x90": "per", "by", "mal")
CENTURY   the words for "century" a Roman numeral may stand before ("XX secolo")
NUMBER    the word for "number" ("n. 5", "nº 5", "#5")
"""

from __future__ import annotations

_EN_NAMES = "ei bi si di i ef ji eich ai jei kei el em en ou pi kiu ar es ti iu vi dabliu eks uai zed".split()


def _names(s: str) -> dict:
    return dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", s.split()))


LETTERS = {
    "it": _names("a bi ci di e effe gi acca i i_lunga kappa elle emme enne o pi cu erre esse ti u vu doppia_vu ics "
                 "ipsilon zeta"),
    "en": _names("ay bee see dee ee ef gee aitch eye jay kay el em en oh pee cue ar ess tee you vee double_u ex wye "
                 "zed"),
    "fr": _names("a bé cé dé e effe gé ache i ji ka elle emme enne o pé ku erre esse té u vé double_vé ixe i_grec "
                 "zède"),
    "de": _names("a be ce de e ef ge ha i jot ka el em en o pe ku er es te u fau we ix ypsilon zet"),
    "es": _names("a be ce de e efe ge hache i jota ka ele eme ene o pe cu erre ese te u uve uve_doble equis ye zeta"),
    "pt": _names("á bê cê dê é efe gê agá i jota capa ele eme ene ó pê quê erre esse tê u vê dáblio xis ípsilon zê"),
    "nl": _names("a bee cee dee ee ef gee ha ie jee ka el em en oo pee kuu er es tee uu vee wee iks ei zet"),
    "tr": _names("a be ce de e fe ge he i je ke le me ne o pe kü re se te u ve çift_ve iks ye ze"),
    "cs": _names("á bé cé dé é ef gé há í jé ká el em en ó pé kvé er es té ú vé dvojité_vé iks ypsilon zet"),
    "pl": _names("a be ce de e ef gie ha i jot ka el em en o pe ku er es te u fał wu iks igrek zet"),
    "ru": _names("а бэ цэ дэ е эф гэ ха и йот ка эль эм эн о пэ ку эр эс тэ у вэ дубль-вэ икс игрек зэт"),
    "et": _names("aa bee tsee dee ee eff gee haa ii jott kaa ell emm enn oo pee kuu err ess tee uu vee kaksis-vee "
                 "iks igrek zett"),
    "hi": _names("ए बी सी डी ई एफ़ जी एच आई जे के एल एम एन ओ पी क्यू आर एस टी यू वी डब्ल्यू एक्स वाई ज़ेड"),
    "ko": _names("에이 비 씨 디 이 에프 지 에이치 아이 제이 케이 엘 엠 엔 오 피 큐 알 에스 티 유 브이 더블유 엑스 와이 제트"),
    "ja": _names("エー ビー シー ディー イー エフ ジー エイチ アイ ジェー ケー エル エム エヌ オー ピー キュー アール エス ティー "
                 "ユー ブイ ダブリュー エックス ワイ ゼット"),
    "sw": _names(" ".join(_EN_NAMES)),
    "ha": _names(" ".join(_EN_NAMES)),
    "yo": _names(" ".join(_EN_NAMES)),
    "ig": _names(" ".join(_EN_NAMES)),
    "zu": _names(" ".join(_EN_NAMES)),
    "xh": _names(" ".join(_EN_NAMES)),
    "sn": _names(" ".join(_EN_NAMES)),
    "lg": _names(" ".join(_EN_NAMES)),
    "rw": _names(" ".join(_EN_NAMES)),
    "am": _names("ኤ ቢ ሲ ዲ ኢ ኤፍ ጂ ኤች ኣይ ጄ ኬ ኤል ኤም ኤን ኦ ፒ ኪው ኣር ኤስ ቲ ዩ ቪ ደብሊው ኤክስ ዋይ ዜድ"),
}
LETTERS = {k: {c: n.replace("_", " ") for c, n in v.items()} for k, v in LETTERS.items()}

ABBR = {
    "it": {"ecc.": "eccetera", "Sig.ra": "signora", "Sig.": "signor", "Dott.ssa": "dottoressa", "Dott.": "dottor",
           "Prof.": "professor", "tel.": "telefono", "Tel.": "telefono", "pag.": "pagina", "art.": "articolo",
           "c.a.": "circa", "ca.": "circa", "es.": "esempio", "max.": "massimo", "min.": "minimo", "p.es.": "per esempio",
           "c/o": "presso", "S.p.A.": "esse pi a", "s.r.l.": "esse erre elle", "IVA inclusa": "iva inclusa"},
    "en": {"e.g.": "for example", "i.e.": "that is", "etc.": "et cetera", "Mr.": "mister", "Mrs.": "missus",
           "Ms.": "miz", "Dr.": "doctor", "approx.": "approximately", "vs.": "versus", "incl.": "including",
           "dept.": "department", "tel.": "telephone", "Tel.": "telephone", "ext.": "extension"},
    "fr": {"M.": "monsieur", "Mme": "madame", "Mlle": "mademoiselle", "etc.": "et cetera", "env.": "environ",
           "tél.": "téléphone", "Tél.": "téléphone", "p. ex.": "par exemple", "c.-à-d.": "c'est-à-dire", "Dr": "docteur"},
    "de": {"z.B.": "zum Beispiel", "z. B.": "zum Beispiel", "usw.": "und so weiter", "bzw.": "beziehungsweise",
           "d.h.": "das heißt", "d. h.": "das heißt", "ca.": "circa", "Dr.": "Doktor", "Str.": "Straße",
           "inkl.": "inklusive", "ggf.": "gegebenenfalls", "evtl.": "eventuell", "Tel.": "Telefon",
           "u.a.": "unter anderem", "max.": "maximal", "min.": "mindestens", "Hr.": "Herr", "Fr.": "Frau",
           "Nr.": "Nummer"},
    "es": {"Sr.": "señor", "Sra.": "señora", "Srta.": "señorita", "etc.": "etcétera", "aprox.": "aproximadamente",
           "Dr.": "doctor", "Dra.": "doctora", "tel.": "teléfono", "Tel.": "teléfono", "p. ej.": "por ejemplo",
           "Ud.": "usted", "Uds.": "ustedes"},
    "pt": {"Sr.": "senhor", "Sra.": "senhora", "etc.": "etcétera", "Dr.": "doutor", "Dra.": "doutora",
           "tel.": "telefone", "Tel.": "telefone", "p. ex.": "por exemplo", "aprox.": "aproximadamente", "V. Sa.": "vossa senhoria"},
    "nl": {"nr.": "nummer", "Nr.": "nummer", "bijv.": "bijvoorbeeld", "enz.": "enzovoort", "ca.": "circa", "d.w.z.": "dat wil zeggen", "dhr.": "de heer",
           "mevr.": "mevrouw", "tel.": "telefoon", "Tel.": "telefoon"},
    "tr": {"vb.": "ve benzeri", "örn.": "örneğin", "Dr.": "doktor", "Tel.": "telefon", "tel.": "telefon"},
    "cs": {"např.": "například", "atd.": "a tak dále", "tzn.": "to znamená", "tj.": "to jest", "tel.": "telefon",
           "Tel.": "telefon", "cca": "cirka"},
    "pl": {"np.": "na przykład", "itd.": "i tak dalej", "itp.": "i tym podobne", "tzn.": "to znaczy", "ul.": "ulica",
           "tel.": "telefon", "Tel.": "telefon", "ok.": "około", "godz.": "godzina"},
    "ru": {"т.е.": "то есть", "т. е.": "то есть", "и т.д.": "и так далее", "и т. д.": "и так далее",
           "и т.п.": "и тому подобное", "ул.": "улица", "тел.": "телефон", "руб.": "рублей", "коп.": "копеек",
           "др.": "другие", "см.": "смотрите"},
    "et": {"nt": "näiteks", "jne": "ja nii edasi", "tel.": "telefon", "u.": "umbes"},
    "sw": {"n.k.": "na kadhalika", "k.m.": "kwa mfano", "Bw.": "Bwana", "Bi.": "Bibi"},
}

FRACTIONS = {
    "it": {"1/2": "un mezzo", "1/3": "un terzo", "2/3": "due terzi", "1/4": "un quarto", "3/4": "tre quarti"},
    "en": {"1/2": "one half", "1/3": "one third", "2/3": "two thirds", "1/4": "one quarter", "3/4": "three quarters"},
    "fr": {"1/2": "un demi", "1/3": "un tiers", "2/3": "deux tiers", "1/4": "un quart", "3/4": "trois quarts"},
    "de": {"1/2": "ein halb", "1/3": "ein Drittel", "2/3": "zwei Drittel", "1/4": "ein Viertel", "3/4": "drei Viertel"},
    "es": {"1/2": "un medio", "1/3": "un tercio", "2/3": "dos tercios", "1/4": "un cuarto", "3/4": "tres cuartos"},
    "pt": {"1/2": "um meio", "1/3": "um terço", "2/3": "dois terços", "1/4": "um quarto", "3/4": "três quartos"},
    "nl": {"1/2": "een half", "1/3": "een derde", "2/3": "twee derde", "1/4": "een kwart", "3/4": "drie kwart"},
    "tr": {"1/2": "yarım", "1/3": "üçte bir", "2/3": "üçte iki", "1/4": "çeyrek", "3/4": "dörtte üç"},
    "cs": {"1/2": "jedna polovina", "1/3": "jedna třetina", "2/3": "dvě třetiny", "1/4": "jedna čtvrtina",
           "3/4": "tři čtvrtiny"},
    "pl": {"1/2": "jedna druga", "1/3": "jedna trzecia", "2/3": "dwie trzecie", "1/4": "jedna czwarta",
           "3/4": "trzy czwarte"},
    "ru": {"1/2": "одна вторая", "1/3": "одна треть", "2/3": "две трети", "1/4": "одна четверть", "3/4": "три четверти"},
    "et": {"1/2": "pool", "1/3": "üks kolmandik", "2/3": "kaks kolmandikku", "1/4": "veerand", "3/4": "kolm veerandit"},
    "hi": {"1/2": "आधा", "1/3": "एक तिहाई", "2/3": "दो तिहाई", "1/4": "एक चौथाई", "3/4": "तीन चौथाई"},
    "ko": {"1/2": "이분의 일", "1/3": "삼분의 일", "2/3": "삼분의 이", "1/4": "사분의 일", "3/4": "사분의 삼"},
    "ja": {"1/2": "二分の一", "1/3": "三分の一", "2/3": "三分の二", "1/4": "四分の一", "3/4": "四分の三"},
    "sw": {"1/2": "nusu", "1/3": "theluthi moja", "2/3": "theluthi mbili", "1/4": "robo", "3/4": "robo tatu"},
}
# abbreviations that can close a sentence: their dot is then the full stop as well
SENTENCE_END = {"eccetera", "et cetera", "und so weiter", "etcétera", "enzovoort", "i tak dalej", "a tak dále",
                "и так далее", "ja nii edasi", "na kadhalika", "ve benzeri", "i tym podobne", "и тому подобное"}

# capitals read as a word, not spelled (case-sensitive; "*" = every language)
AS_WORD = {"*": {"PIN", "SIM", "IBAN", "NATO", "NASA", "UNESCO", "UNICEF", "IKEA", "FIFA", "UEFA", "LED", "WiFi"},
           "it": {"IVA", "CAP", "ONU", "RAI", "INPS", "FIAT", "ISEE", "ANAS", "TAR", "ASL"},
           "fr": {"TVA", "ONU", "SNCF", "OTAN"}, "es": {"IVA", "ONU", "OTAN", "RENFE"}, "pt": {"IVA", "ONU", "OTAN"},
           "de": {"NATO", "ADAC", "DAX"}, "en": {"ASAP", "AIDS"}}
UNICODE_FRACTIONS = {"½": "1/2", "⅓": "1/3", "⅔": "2/3", "¼": "1/4", "¾": "3/4"}

RANGE = {"it": "da {a} a {b}", "en": "{a} to {b}", "fr": "de {a} à {b}", "de": "{a} bis {b}", "es": "de {a} a {b}",
         "pt": "de {a} a {b}", "nl": "{a} tot {b}", "tr": "{a} ile {b} arası", "cs": "{a} – {b}", "pl": "{a} – {b}",
         "ru": "{a} – {b}", "et": "{a} kuni {b}", "hi": "{a} से {b}", "ko": "{a}에서 {b}", "ja": "{a}から{b}",
         "sw": "{a} hadi {b}", "ha": "{a} zuwa {b}", "yo": "{a} sí {b}", "ig": "{a} ruo {b}", "zu": "{a} kuya ku-{b}",
         "xh": "{a} ukuya ku-{b}", "sn": "{a} kusvika {b}", "lg": "{a} okutuuka ku {b}", "rw": "{a} kugeza {b}",
         "am": "ከ{a} እስከ {b}"}
TIME_RANGE = {"it": "dalle {a} alle {b}", "fr": "de {a} à {b}", "es": "de {a} a {b}", "pt": "das {a} às {b}",
              "de": "von {a} bis {b}", "nl": "van {a} tot {b}", "en": "from {a} to {b}"}
BY = {"it": "per", "en": "by", "fr": "par", "de": "mal", "es": "por", "pt": "por", "nl": "bij", "tr": "çarpı",
      "cs": "krát", "pl": "na", "ru": "на", "et": "korda", "hi": "गुणा", "ko": "곱하기", "ja": "かける", "sw": "kwa",
      "ha": "da", "yo": "ní", "ig": "na", "zu": "ngo", "xh": "ngo", "sn": "ne", "lg": "ku", "rw": "kuri", "am": "በ"}
CENTURY = {"it": "secolo", "en": "century", "fr": "siècle", "de": "Jahrhundert", "es": "siglo", "pt": "século",
           "nl": "eeuw", "pl": "wiek", "ru": "век", "cs": "století", "tr": "yüzyıl", "et": "sajand"}
NUMBER = {"it": "numero", "en": "number", "fr": "numéro", "de": "Nummer", "es": "número", "pt": "número",
          "nl": "nummer", "tr": "numara", "cs": "číslo", "pl": "numer", "ru": "номер", "et": "number", "hi": "नंबर",
          "ko": "번", "ja": "番", "sw": "namba", "ha": "lamba", "yo": "nọ́mbà", "ig": "nọmba", "zu": "inombolo",
          "xh": "inombolo", "sn": "nhamba", "lg": "namba", "rw": "nimero", "am": "ቁጥር"}

# not checked by a native speaker yet (letter names, abbreviations, range / dimension words)
VERIFIED_NOT = ("sw", "ha", "yo", "ig", "zu", "xh", "sn", "lg", "rw", "am", "hi", "ko", "ja", "et", "tr")


def letters(lang: str) -> dict:
    """The letter names of a language; English names for a language without its own list."""
    return LETTERS.get(lang) or LETTERS["en"]
