import json, sys, collections
rows = sorted((json.loads(l) for l in open(sys.argv[1])), key=lambda r: r['pair'])
assert len(rows) == 400 and [r['pair'] for r in rows] == list(range(400))
parts = ["Basic","Simple regular","Strongly regular","Extension","CFI","4-vertex condition","Distance-regular"]
paper = {"Basic":(60,60,60,3,60),"Simple regular":(50,50,50,34,50),"Strongly regular":(0,0,50,1,50),
         "Extension":(100,97,100,26,100),"CFI":(60,4,12,8,16),"4-vertex condition":(0,0,0,0,0),
         "Distance-regular":(0,0,0,2,2)}
cols = ["fwl2","deg_str","spectrum","rank","all"]
tot = collections.Counter(); ptot = collections.Counter()
print(f"{'part':20s} " + " ".join(f"{c:>9s}" for c in ["1-WL"]+cols) + "   paper (2FWL,deg,spec,rank,all)")
for p in parts:
    R = [r for r in rows if r['part']==p]
    v = [sum(r['wl1'] for r in R), sum(r['fwl2'] for r in R)] + [sum(r['sep'][c] for r in R) for c in cols[1:]]
    for c,x in zip(["wl1"]+cols, v): tot[c]+=x
    for c,x in zip(cols, paper[p]): ptot[c]+=x
    flag = "" if tuple(v[1:]) == paper[p] else "   <-- MISMATCH"
    print(f"{p+f' ({len(R)})':20s} " + " ".join(f"{x:9d}" for x in v) + f"   {paper[p]}{flag}")
print(f"{'total (400)':20s} " + " ".join(f"{tot[c]:9d}" for c in ["wl1"]+cols) + f"   {tuple(ptot[c] for c in cols)}")
# consistency checks
sf = [r['pair'] for r in rows if r['sep']['spectrum'] != r['sep']['spectrum_float']]
print("float-vs-exact spectral disagreements:", sf)
bad_k = [(r['pair'], s['s'], s['spec_cert']['k']) for r in rows for s in r['scales'] if s['spec_cert'] and s['spec_cert']['k'] > 6]
print("spectral separations needing k>6 at every separating scale:",
      [r['pair'] for r in rows if r['sep']['spectrum'] and min(s['spec_cert']['k'] for s in r['scales'] if s['spec_cert']) > 6])
print("deg/str separations outside 2-FWL:", [r['pair'] for r in rows if r['sep']['deg_str'] and not r['fwl2']])
print("spectral separations outside 2-FWL:", [r['pair'] for r in rows if r['sep']['spectrum'] and not r['fwl2']])
print("rank separations outside 2-FWL:", [r['pair'] for r in rows if r['sep']['rank'] and not r['fwl2']])
print("BS(all) outside 2-FWL:", len([r for r in rows if r['sep']['all'] and not r['fwl2']]),
      "| 2-FWL outside BS(all):", len([r for r in rows if r['fwl2'] and not r['sep']['all']]))
print("reliability pairs separated by anything:", [r['pair'] for r in rows if r['reliability']['all'] or r['reliability']['wl1'] or r['reliability']['spectrum_float']])
print("pairs with n or m different:", [r['pair'] for r in rows if r['n'][0]!=r['n'][1] or r['m'][0]!=r['m'][1]])
rk = [r['pair'] for r in rows if r['sep']['rank']]
print("the %d rank-separated pairs:" % len(rk), rk)
print("max n:", max(r['n'][0] for r in rows), "| sizes by part:", {p: sorted({r['n'][0] for r in rows if r['part']==p}) for p in parts})
