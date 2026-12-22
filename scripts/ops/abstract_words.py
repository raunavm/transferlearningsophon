"""Words of the abstract with the self-supervised parts off, and for every case with them on (limit 200). Run from the root of the paper's worktree."""
import re,pathlib,itertools
V=pathlib.Path("paper/journal/v2"); a=(V/"abstract.tex").read_text(); c=(V/"ssl_cases.tex").read_text()
def sent(k): return re.search(rf"(?ms)^\\newcommand\{{\\Ssl{k}\}}\{{(.*?)\}}$(?=\n\\newcommand|\n%|\s*\Z)",c)[1]
def words(t):
    t=re.sub(r"\\TpV\w+(\{\})?"," X ± Y ",t); t=re.sub(r"\\(abs|)mean\{[^}]*\}"," N ",t); t=re.sub(r"\\mbox\{(.*?)\}",r"\1",t); t=re.sub(r"\\V\w+(\{\})?|\\K\w+(\{\})?","N",t); t=re.sub(r"~"," ",t)
    return len([w for w in t.split() if re.search(r"\w",w)])
P=r"\\ifdefined\\VSslName(.*?)\\else(.*?)\\fi"
print("off",words(re.sub(P,lambda m:m[2],a,flags=re.S)))
r={}
for A,B,fa,fb in itertools.product(("below","level","above","full"),repeat=4):
    m={"VSslCaseAcc":A,"VSslCaseBb":B,"VSslFtSameAcc":"yes" if A==fa else "no","VSslFtSameBb":"yes" if B==fb else "no","VSslCaseFtAcc":fa,"VSslCaseFtBb":fb}
    t=re.sub(P,lambda m:m[1],a,flags=re.S)
    while (n:=re.sub(r"\\sslcase\{(\w+)\}\{\\(\w+)\}",lambda x:sent(x[1]+m[x[2]]),t))!=t: t=n
    r[A,B,fa,fb]=(words(t),t)
w=sorted(r,key=lambda k:-r[k][0]); print(w[0],r[w[0]][0]); s=[k for k in w if k[:2]==k[2:]]; print(s[0],r[s[0]][0]); i=r[w[0]][1].index("With an attentive"); print(r[w[0]][1][i:])
