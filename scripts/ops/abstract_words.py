"""Words of the abstract with the self-supervised parts off, and for every case with them on (limit 200). Run from the root of the paper's worktree."""
import itertools, pathlib, re
V = pathlib.Path("paper/journal/v2")
a, c = (V / "abstract.tex").read_text(), (V / "ssl_cases.tex").read_text()
CASES = ("below", "level", "above", "full")


def sent(k):
    return re.search(rf"(?ms)^\\newcommand\{{\\Ssl{k}\}}\{{(.*?)\}}$(?=\n\\newcommand|\n%|\s*\Z)", c)[1]


def words(t):
    t = re.sub(r"\\TpV\w+(\{\})?", " X ± Y ", t)
    t = re.sub(r"\\(abs|)mean\{[^}]*\}", " N ", t)
    t = re.sub(r"\\mbox\{(.*?)\}", r"\1", t)
    t = re.sub(r"\\V\w+(\{\})?|\\K\w+(\{\})?", "N", t).replace("~", " ")
    return len([w for w in t.split() if re.search(r"\w", w)])


P = r"\\ifdefined\\VSslName(.*?)\\else(.*?)\\fi"
print("off", words(re.sub(P, lambda m: m[2], a, flags=re.S)))
got = {}
for acc, big, facc, fbig in itertools.product(CASES, repeat=4):
    m = {"VSslCaseAcc": acc, "VSslCaseBigBb": big, "VSslCaseFtAcc": facc, "VSslCaseFtBigBb": fbig,
         "VSslFtSameAcc": "yes" if acc == facc else "no", "VSslFtSameBigBb": "yes" if big == fbig else "no"}
    t = re.sub(P, lambda x: x[1], a, flags=re.S)
    while (n := re.sub(r"\\sslcase\{(\w+)\}\{\\(\w+)\}", lambda x: sent(x[1] + m[x[2]]), t)) != t:
        t = n
    got[acc, big, facc, fbig] = words(t), t
for name, keys in (("longest", got), ("longest with equal readouts", [k for k in got if k[:2] == k[2:]])):
    k = max(keys, key=lambda x: got[x][0])
    print(name, k, got[k][0], "|", " ".join(got[k][1].split())[-420:])
