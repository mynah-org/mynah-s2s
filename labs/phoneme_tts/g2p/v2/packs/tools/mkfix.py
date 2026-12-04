"""Write fixtures.tsv for each pack: word, expected IPA, rule group, kind, pre-rule variant, expected flags.

These are ENGINE CONFORMANCE checks: the expected IPA was written by hand from the pack's rule specification and
reviewed, and the helper asserts the engine reproduces it. They are not native-speaker pronunciations.
kind: corpus = the word occurs in corpus_words; standard = standard spelling not in the snapshot corpus;
synthetic = a code probe with no claim that the word is attested."""
import sys
from g2p import g2p, ROOT
F = {
'zu': """ukuthi ukʼutʰi aspirated
phakathi pʰakʼatʰi ejective_vs_aspirated
kakhulu kʼakʰulu aspirated
pata pʼatʼa ejective syn
idolobha idɔlɔbʱa slack_bh
bala ɓala implosive
bhala bʱala slack_bh
umbhoshongo um̩bʱɔʃɔŋɡɔ syllabic_m+mbh
ambhishi ambʱiʃi mbh
uhambo uhambɔ mb
abantu aɓantu nasal_stop
inkampani iŋkampani velar_nasal+mp
zonke zɔŋkɛ velar_nasal
ngemva ŋɡɛmva ng
eziningi ɛziniŋɡi ng
ezintsha ɛzint͡ʃʼa tsh
cishe ǀiʃɛ click_dental+sh
ukuqonda ukʼuǃɔnda click_alveolar
uxolo uǁɔlɔ click_lateral
cha ǀʰa click_aspirated
isiqhingi isiǃʰiŋɡi click_aspirated
sokuxhasa sɔkʼuǁʰasa click_aspirated
yokugcina jɔkʼuᶢǀʱina click_slack
igqoka iᶢǃʱɔkʼa click_slack
gxuma ᶢǁʱuma click_slack
kancane kʼaᵑǀanɛ click_nasal
inqubo iᵑǃuɓɔ click_nasal
inxusa iᵑǁusa click_nasal
imingcele imiᵑǀʱɛlɛ click_nasal_slack
ingqondo iᵑǃʱɔndɔ click_nasal_slack
ingxenye iᵑǁʱɛɲɛ click_nasal_slack+ny
kahle kʼaɬɛ lateral_fric
ukudla ukʼuɮa lateral_fric
indlela indɮɛla ndl
izinhlobo izint͡ɬɔɓɔ nhl
hhayi ɦaji hh
amahhashi amaɦaʃi hh+sh
manje maɲd͡ʒɛ nj
jabula d͡ʒaɓula j
umthetho um̩tʰɛtʰɔ syllabic_m
umsebenzi um̩sɛɓɛnzi syllabic_m
umuntu umuntu no_syllabic_m
ngumsebenzi ŋɡum̩sɛɓɛnzi syllabic_m_copulative
emsebenzini ɛm̩sɛɓɛnzini syllabic_m_locative
nomsebenzi nɔm̩sɛɓɛnzi syllabic_m_coalesced
emhlabeni ɛm̩ɬaɓɛni syllabic_m_locative
kamsebenzi kʼamsɛɓɛnzi unresolved_m syn f=zu_unresolved_syllabic_m
um! um no_consonant_context syn
embuzini ɛmbuzini class9_mb_not_syllabic syn
futhi futʰi f
umhlaba um̩ɬaɓa syllabic_m+hl
kanye kʼaɲɛ ny
""",
'yo': """àwọn a˩wɔ̃ nasal_vowel+mid_in_toned
àwọn a˩wɔ̃˧ nasal_vowel+mid_in_toned+fullymarked v=fullymarked
wọ́n wɔ̃˥ nasal_vowel_high
ìbọn i˩bɔ̃ nasal_vowel
ìbọn i˩bɔ̃˧ nasal_vowel+fullymarked v=fullymarked
fún fũ˥ nasal_high
fun fũ untoned
ohun ohũ untoned_nasal
òfin o˩fĩ nasal_in
òfin o˩fĩ˧ nasal_in+fullymarked v=fullymarked
ìyẹn i˩jɛ̃ nasal_en
ìyẹn i˩jɛ̃˧ nasal_en+fullymarked v=fullymarked
ènìyàn e˩ni˩jã˩ nasal_low
inú inu˥ onset_n
inú i˧nu˥ onset_n+fullymarked v=fullymarked
ninu ninu onset_n_untoned
ẹranko ɛɾãko nasal_before_C
gbogbo ɡ͡boɡ͡bo labial_velar
ìgbà i˩ɡ͡ba˩ labial_velar
pé k͡pe˥ labial_velar_p
ṣe ʃe sh
oṣù oʃu˩ sh
oṣù o˧ʃu˩ sh+fullymarked v=fullymarked
ojú oɟu˥ j
ojú o˧ɟu˥ j+fullymarked v=fullymarked
lórí lo˥ɾi˥ r
ẹ ɛ open_mid
ọmọ ɔmɔ open_mid
ọjọ́ ɔɟɔ˥ tone_on_dotted
ọjọ́ ɔ˧ɟɔ˥ tone_on_dotted+fullymarked v=fullymarked
ń n̩˥ syllabic_nasal
ńlá n̩˥la˥ syllabic_nasal
ǹkan ŋ̩˩kã syllabic_velar
ǹkan ŋ̩˩kã˧ syllabic_velar+fullymarked v=fullymarked
nǹkan n̩ŋ̩˩kã syllabic_mid
nǹkan n̩˧ŋ̩˩kã˧ syllabic_mid+fullymarked v=fullymarked
nkan ŋ̩kã syllabic_untoned
àǹfàní a˩m̩˩fa˩ni˥ syllabic_labial
ḿbọ̀ m̩˥bɔ˩ syllabic_m
náà na˥a˩ long_by_two_vowels
láti la˥ti high_mid
láti la˥ti˧ high_mid+fullymarked v=fullymarked
àti a˩ti low_mid
àti a˩ti˧ low_mid+fullymarked v=fullymarked
tí ti˥ high
ti ti untoned
sì si˩ low
ilé ile˥ mid_high
ilé i˧le˥ mid_high+fullymarked v=fullymarked
ìlú i˩lu˥ low_high
yìí ji˩i˥ y
wípé wi˥k͡pe˥ w
bá ba˥ b
dé de˥ d
hàn hã˩ h+nasal_low
kò ko˩ k
mo mo m
ọ́́n ɔ̃˥ duplicate_mark_dedup syn f=yo_duplicate_tone_mark
ọ́̀n ɔ̃˥ conflicting_marks_first_wins syn f=yo_conflicting_tone_marks
ọ́n ɔ̃˥ nasal_high_control syn
ọ́n ɔ̃˥ decomposed_underdot_tone syn
ḿ m̩˥ written_syllabic_m
m̀ m̩˩ written_syllabic_m syn
m̄ m̩˧ written_syllabic_m_mid syn
lāti la˧ti macron_mid syn
lāti la˧ti˧ macron_mid+fullymarked syn v=fullymarked
āgbọn a˧ɡ͡bɔ̃˧ macron_mid+fullymarked syn v=fullymarked
ti ti untoned+fullymarked v=fullymarked
""",
'ha': """'yan j̰an apostrophe_y
‘yan j̰an apostrophe_y_curly
ƴan j̰an hooked_y
taɓa taɓa implosive
ɓangaren ɓaŋɡaɽen implosive+velar_nasal
ɗaya ɗaja implosive
waɗanda waɗanda implosive
ƙasa kʼasa ejective
buƙatar bukʼataɽ ejective
tsarin t͡sʼaɽin ejective_affricate
matsayin mat͡sʼajin ejective_affricate
shi ʃi sh
cikin t͡ʃikin c
wajen wad͡ʒen j
akwai akʷai labialised
gwamnati ɡʷamnati labialised
ƙwayar kʼʷajaɽ labialised_ejective
kyau kʲau palatalised
gyara ɡʲaɽa palatalised
ƙyauren kʼʲauɽen palatalised_ejective
fyaɗe ɸʲaɗe palatalised_f
jama'a d͡ʒamaʔa glottal_stop
ma'ana maʔana glottal_stop
al'adu alʔadu glottal_stop
ruwa ɽuwa rhotic
kamar kamaɽ rhotic
tafiya taɸija f
amfani amɸani f
yankin jaŋkin velar_nasal
kungiyar kuŋɡijaɽ hookless_input
ƙungiyar kʼuŋɡijaɽ velar_nasal+ejective
wannan wanːan geminate
amma amːa geminate
yadda jadːa geminate
Allah alːah geminate
raayi ɽaːji written_long_probe syn
ra'ayi ɽaʔaji glottal_stop
‘yaro’ jaɽo quote_pair f=ha_quote_pair_stripped
yaro jaɽo quote_pair_control
jamaʼa d͡ʒamaʔa modifier_apostrophe_glottal
ʼyan j̰an modifier_apostrophe_y
dàagà daː˩ɡa˩ combined_length_tone f=ha_combined_length_tone
mā̀ maː˩ macron_plus_grave syn f=ha_combined_length_tone
nƙya ŋkʼʲa nasal+palatalised_ejective syn
nkyau ŋkʲau nasal+palatalised syn
daga daɡa unwritten_tone_length_source_example
dàgà da˩ɡa˩ written_low_tone_source_example
hausa hausa diphthong_unmarked
zuwa zuwa z
mutum mutum m
lokaci lokat͡ʃi c
dole dole d
bayan bajan y
""",
'lg': """abantu abaːntu implicit_long_NC
ekintu eciːntu implicit_long_NC+soft_k
ekyuma ecuːma implicit_long_Cy
omwana omwaːna implicit_long_Cw
kye ce final_short_Cy
bwe bwe final_short_Cw
ggwanga ɡːwaːŋɡa geminate+Cw+NC
eggwanga eɡːwaːŋɡa geminate
okugenda okuɡeːnda implicit_long_NC
ensimbi eːnsiːmbi NC_initial_vowel
enkola eːŋkola velar_nasal
nkola ŋkola initial_NC
bulungi buluːɲɟi palatal_nasal_soft_g
nga ŋɡa ng
ng'abantu ŋabaːntu initial_ng_default f=lg_initial_ng_apostrophe
ng'ate ŋate initial_ng_default f=lg_initial_ng_apostrophe
ng'aanya ŋaːɲa initial_ng_alias syn f=lg_initial_ng_apostrophe
bwe! bwe punctuation_final syn
kye? ce punctuation_final syn
nng'oma ŋːoma geminate_velar_nasal
eŋŋoma eŋːoma geminate_velar_nasal
ŋaanya ŋaːɲa velar_nasal_letter
nnyo ɲːo nny
ennyanja eɲːaːɲɟa nny+nj
kumenya kumeɲa ny
kino cino soft_k
gya ɟa gy
gyabwe ɟaːbwe gy+long
bbiri bːiɾi geminate+r
kkumi kːumi geminate
kyokka cokːa geminate_short
emmere emːeɾe geminate_m
abaana abaːna written_long
okubeera okubeːɾa written_long+r
kkooti kːoːti written_long
mbeera mbeːɾa mb
uganda uɡaːnda nd
nsonga nsoːŋɡa ns
njagala ɲɟaɡala nj
era eɾa r
eri eɾi r
olugero oluɡeɾo l_r
tuli tuli l
waggulu waɡːulu gg
ffe fːe ff
zzaala zːaːla zz
""",
'rw': """rwanda ɾʷanda labialised_r
rwose ɾʷose labialised
ntabwo ntaβʷo labialised_b
hamwe hamʷe labialised_m
twese tʷese labialised_t
kwiga kʷiɡa labialised_k
abigishwa aβiɡiʃʷa shw
buryo βuɾʲo palatalised_r
byose βʲose palatalised_b
imyaka imʲaka palatalised_m
cyane cane cy
icyo ico cy
kujya kuɟa jy
wanjye waɲɟe njy
gushyira ɡuçiɾa shy
nshya nça nshy
gupfa ɡup͡fa pf
urupfu uɾup͡fu pf
ndetse ndet͡se ts
itsinda it͡sinda ts
intsinzi int͡sinzi nts
benshi βenʃi sh
ngo ŋɡo ng_standalone
kugirango kuɡiɾaŋɡo ng_joined_spelling
cyangwa caŋɡʷa ngw
nka ŋka nk
nkunda ŋkunda nk
mbere mbeɾe mb
imbaraga imbaɾaɡa mb_vs_b
abantu aβantu b
hejuru heʒuɾu j
nyuma ɲuma ny
kumenya kumeɲa ny
nziza nziza nz
guca ɡut͡ʃa c
amazi amazi z
ifaranga ifaɾaŋɡa f
vuga vuɡa v
mu mu m
ku ku k
muri muɾi r
ni ni n
leta leta l
""",
}
from flags import flags
CORPUS = {l: {x.split("\t")[0] for x in (ROOT / "corpus_words" / f"words_{l}.tsv").read_text(encoding="utf-8").splitlines()}
          for l in F}
for lang, txt in F.items():
    rows, bad = [], 0
    for line in txt.strip().splitlines():
        w, ipa, grp, *opt = line.split(" ")
        syn = "syn" in opt
        var = next((o[2:] for o in opt if o.startswith("v=")), "")
        fl = next((o[2:] for o in opt if o.startswith("f=")), "")
        kind = "synthetic" if syn else ("corpus" if w in CORPUS[lang] else "standard")
        got = g2p(lang, w, var or None)
        if got != ipa:
            print(f"MISMATCH {lang} {w} [{var}]: expected {ipa} engine {got}"); bad += 1
        gotf = ",".join(flags(lang, w))
        if gotf != fl:
            print(f"FLAG MISMATCH {lang} {w}: expected {fl!r} got {gotf!r}"); bad += 1
        rows.append("\t".join([w, ipa, grp, kind, var or "-", fl or "-"]))
    head = "word\tipa\tgroup\tkind\tvariant\tflags\n"
    (ROOT / "packs" / lang / "fixtures.tsv").write_text(head + "\n".join(rows) + "\n", encoding="utf-8")
    print(lang, len(rows), "fixtures", bad, "mismatches")
