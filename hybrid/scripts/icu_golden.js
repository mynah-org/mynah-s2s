// The reference spellouts the engine's CLDR number interpreter (hybrid/text/rbnf.py) is checked against.
//   jjs -cp icu4j-76.1.jar hybrid/scripts/icu_golden.js -- golden.tsv     (Java 8's jjs; ICU4J from Maven Central)
// Output: lang <TAB> rule set <TAB> number <TAB> ICU's words, for a fixed number sample and every public rule set.
// hybrid/tests/data/rbnf_golden.tsv is a subset of it (see hybrid/text/data/README.md).
var RBNF = Java.type("com.ibm.icu.text.RuleBasedNumberFormat");
var ULocale = Java.type("com.ibm.icu.util.ULocale");
var langs = "it en fr de es pt nl ko tr ja cs hi pl ru et sw am".split(" ");
var nums = [];
for (var i = 0; i <= 1100; i++) nums.push(i);
var extra = [1999, 2000, 2001, 2010, 2024, 2026, 2100, 3456, 9999, 10000, 10001, 11000, 12345, 20000, 21000, 99999,
  100000, 100001, 101000, 123456, 200000, 999999, 1000000, 1000001, 1200000, 2000000, 2500000, 21000000, 123456789,
  1000000000, 2000000000, 1500, 1234, 1801, 5000, 7000, 8888, 15000, 50000, 70000, 80000, 90000, 300000, 4000000];
var seed = 12345;
function rnd(m) { seed = (seed * 1103515245 + 12345) % 2147483648; return seed % m; }
for (var k = 0; k < 400; k++) extra.push(rnd(10000));
for (var k = 0; k < 300; k++) extra.push(rnd(1000000));
for (var k = 0; k < 150; k++) extra.push(rnd(2000000000));
nums = nums.concat(extra);
var out = new java.io.PrintWriter(new java.io.OutputStreamWriter(new java.io.FileOutputStream(arguments[0]), "UTF-8"));
for (var li = 0; li < langs.length; li++) {
  var f = new RBNF(new ULocale(langs[li]), RBNF.SPELLOUT);
  var sets = f.getRuleSetNames();
  for (var si = 0; si < sets.length; si++) {
    var rs = sets[si];
    for (var j = 0; j < nums.length; j++) out.println(langs[li] + "\t" + rs + "\t" + nums[j] + "\t" + f.format(nums[j], rs));
    var neg = [-1, -5, -42, -1000];
    for (var j = 0; j < neg.length; j++) out.println(langs[li] + "\t" + rs + "\t" + neg[j] + "\t" + f.format(neg[j], rs));
  }
}
out.close();
