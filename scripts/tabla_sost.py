import csv, glob, sys, statistics as st
def pct(v,p):
    v=sorted(v); 
    return v[min(len(v)-1,int(round(p/100*(len(v)-1))))] if v else None
for rt in ("arm","ort"):
    d=glob.glob(f"sostenida/{rt}/*")[0]
    tel=list(csv.reader(open(f"{d}/telemetria.csv")))
    inf=list(csv.DictReader(open(f"{d}/inferencias.csv")))
    print(f"== {rt}")
    print("fase      ventana  n     inf/s  p50    p95    p99    tmax  reloj_min  %suave %tope %freno")
    for fase in ("normal","cuatro"):
        fi=[r for r in inf if r["fase"]==fase]
        if not fi: continue
        t0=float(fi[0]["t"])
        ft=[r for r in tel if r[1]==fase]
        for w in range(6):
            a,b=t0+w*300,t0+(w+1)*300
            ms=[float(r["ms"]) for r in fi if a<=float(r["t"])<b]
            te=[r for r in ft if a<=float(r[0])<b]
            if not ms: continue
            th=[int(r[4],16) for r in te]
            f=lambda m: 100*sum(1 for x in th if x&m)/max(1,len(th))
            print(f"{fase:8s} {w*5:3d}-{w*5+5:<3d} {len(ms):5d} {len(ms)/300:6.1f} {pct(ms,50):6.1f} {pct(ms,95):6.1f} {pct(ms,99):6.1f} {max(float(r[2]) for r in te):5.1f} {min(float(r[5]) for r in te):7.0f}  {f(8):5.0f} {f(2):5.0f} {f(4):5.0f}")
        ms=[float(r["ms"]) for r in fi]
        print(f"{fase:8s} total   {len(ms):6d} {len(ms)/1800:6.1f} {pct(ms,50):6.1f} {pct(ms,95):6.1f} {pct(ms,99):6.1f}")
