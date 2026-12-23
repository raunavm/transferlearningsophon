#!/bin/bash
# scripts/ops/test_results.sh <commit7>-<label>...: the last line and the failures of finished test jobs, through the pull pod
kubectl --request-timeout=50s exec -i -n cms-ml "$(kubectl get pods -n cms-ml -o name | grep pull-host-raunav | head -1)" -- python3 - "$@" <<'P'
import re,sys
for l in sys.argv[1:]:
    t=open(f'/data/results/tests/{l}/pytest.txt').read(); print('==',l,t.strip().splitlines()[-1])
    seen=set()
    for m in re.finditer(r'^_+ ([A-Za-z].*?) _+\n(.*?)(?=^_+ [A-Za-z].* _+$|^={3,})',t,re.M|re.S):
        e='\n'.join(x[:330] for x in m.group(2).splitlines() if x.startswith('E ')); k=e[:200]
        print('##',m.group(1),'(same as above)' if k in seen else '\n'+e[:1200]); seen.add(k)
P
