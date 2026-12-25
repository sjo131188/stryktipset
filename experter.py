"""Slår experternas Stryktipstips oddsen, och vilken vikt ska de få i en blandning med oddsen?

Källa: tipsmedoss.com, en text med tecken per match. Bara tecknen utvärderas, inte resonemangen.
Artiklar ändras ibland efter spelstopp, vilket i så fall gynnar experten.
Kräver data/svs/ (hamta_stryktipset.py). Sidorna sparas i data/experter/.  Kör: python experter.py
"""
import concurrent.futures as cf
import html
import json
import re
import time
import unicodedata
import urllib.request
from datetime import datetime, timedelta

import numpy as np
from scipy.optimize import minimize

import backtest as bt

SAJT = "https://tipsmedoss.com/"
CACHE = bt.DATA / "experter"


def läs(u: str) -> bytes:
    req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
    return urllib.request.urlopen(req, timeout=30).read()


def get(u):
    f=CACHE/(re.sub(r'\W+','_',u)[-150:]+'.html')
    if not f.exists():
        try: f.write_bytes(läs(u))
        except Exception as e: return u,None
        time.sleep(0.3)
    return u,f.read_text(errors='ignore')


def hämta() -> list[dict]:
    """Artiklar från 2022 (startodds finns från dess), per match: (nummer, hemma, borta, tecken)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    kartor = [f"{SAJT}post-sitemap{i}.xml" for i in ["", *range(2, 14)]]
    with cf.ThreadPoolExecutor(4) as ex:
        xml = b"".join(ex.map(läs, kartor)).decode()
    urls = sorted(set(re.findall(SAJT + r"20(?:2[2-9])/[^<]*stryktips[^<]*", xml)))
    out=[]
    with cf.ThreadPoolExecutor(4) as ex:
        for u,s in ex.map(get,urls):
            if s is None: out.append({'url':u,'fel':True}); continue
            pub=re.search(r'"datePublished":"([^"]+)',s); mod=re.search(r'"dateModified":"([^"]+)',s)
            t=re.sub(r'<(script|style)\b.*?</\1>','',s,flags=re.S)
            t=html.unescape(re.sub(r'<[^>]+>','',re.sub(r'</(p|h\d|div|li)>|<br\s*/?>','\n',t))).replace('\xa0',' ')
            m=re.findall(r'^\s*(\d{1,2})\s*\.\s*([^\n,]+?)\s+[–—-]\s+([^\n,]+?)\s*,\s*([1Xx2](?:[ \-,/]*[1Xx2]){0,2})\s*$',t,flags=re.M)
            out.append({'url':u,'pub':pub and pub[1],'mod':mod and mod[1],'m':[(int(n),h,a,''.join(sorted(set(re.findall('[1X2]',g.upper()))))) for n,h,a,g in m if 1<=int(n)<=13]})
    return out


def main() -> None:
    T='1X2'
    omg={o['nr']:o for o in bt.ladda()}
    meta={}
    for nr in omg:
        d=json.loads((bt.DATA/'svs'/f'{nr}.json').read_text()); ev=sorted(d['drawEvents'],key=lambda e:e['eventNumber'])
        meta[nr]=(datetime.fromisoformat(d['regCloseTime']),[e['eventDescription'] for e in ev])
    def n(s): return re.sub('[^a-z]','',unicodedata.normalize('NFKD',s.lower()).encode('ascii','ignore').decode())[:4]
    rows={}
    for a in hämta():
        if not a.get('m'): continue
        pub=datetime.fromisoformat(a['pub']); tips={k:(h,aw,s) for k,h,aw,s in a['m']}
        best=max(((sum(n(h) in n(meta[nr][1][k-1]) or n(aw) in n(meta[nr][1][k-1]) for k,(h,aw,s) in tips.items()),nr) for nr in omg if timedelta(days=-1)<meta[nr][0]-pub<timedelta(days=9)),default=(0,None))
        if best[0]<8: continue
        nr=best[1]; late=datetime.fromisoformat(a['mod'])>meta[nr][0]
        ok={k-1:s for k,(h,aw,s) in tips.items() if n(h) in n(meta[nr][1][k-1]) or n(aw) in n(meta[nr][1][k-1])}
        rows[nr]=(ok,late)
    M=[(nr,omg[nr]['q'][i],omg[nr]['f'][i],omg[nr]['rad'][i],np.array([t in s for t in T],float),late) for nr,(ok,late) in sorted(rows.items()) for i,s in ok.items()]
    g=np.array([m[0] for m in M]); Q=np.stack([m[1] for m in M]); F=np.stack([m[2] for m in M]); y=np.array([m[3] for m in M]); S=np.stack([m[4] for m in M]); late=np.array([m[5] for m in M])
    I=np.arange(len(M)); k=S.sum(1); U,gi=np.unique(g,return_inverse=True); G=len(U); rng=np.random.default_rng(0)
    assert G > 200 and len(M) > 3000, (G, len(M))  # sidans format kan ändras
    print(f'{G} omgångar, {len(M)} matcher, {U.min()}-{U.max()}; andel artiklar ändrade efter spelstopp {np.mean([v[1] for v in rows.values()]):.2f}')
    def ci(num,den):
        a=np.bincount(gi,num,G); b=np.bincount(gi,den,G); s=rng.integers(0,G,(3000,G)); return a.sum()/b.sum(), np.percentile(a[s].sum(1)/b[s].sum(1),[2.5,97.5]).round(3)
    hit=S[I,y]
    for nm,m in [('1 tecken',k==1),('2 tecken',k==2),('alla',k<3),('tidig artikel',(k<3)&~late),('ändrad efter stopp',(k<3)&late)]:
        print(f'{nm:20} n {m.sum():5} träff {hit[m].mean():.3f} oddsen {(Q*S).sum(1)[m].mean():.3f} folket {(F*S).sum(1)[m].mean():.3f} kvot mot odds {ci(hit*m,(Q*S).sum(1)*m)}')
    for t,c in enumerate(T):
        m=(k==1)&(S[:,t]==1)
        if m.any(): print(f'spik {c}: n {m.sum()} träff {hit[m].mean():.3f} odds {Q[m,t].mean():.3f} folk {F[m,t].mean():.3f}')
    # blandning: p ∝ q^a * exp(b1*spik + b2*gardering)
    X=np.stack([S*(k==1)[:,None],S*(k==2)[:,None]],2); lq=np.log(Q); H=np.eye(3)[y]
    def pr(t,m):
        z=t[0]*lq[m]+X[m]@t[1:]; z=np.exp(z-z.max(1,keepdims=True)); return z/z.sum(1,keepdims=True)
    nll=lambda t,m:-np.log(pr(t,m)[np.arange(m.sum()),y[m]]).sum()
    fit=lambda m:minimize(nll,[1,0,0],args=(m,),method='BFGS')
    al=np.ones(len(M),bool); r=fit(al); se=np.sqrt(np.diag(r.hess_inv))
    print('a, b_spik, b_gardering =',r.x.round(3),'±2SE',(2*se).round(3))
    cut=U[int(.6*G)]; tr,te=g<cut,g>=cut; t=fit(tr).x
    d=-np.log(pr(t,te)[np.arange(te.sum()),y[te]])+np.log(Q[te,y[te]])
    a0=minimize(lambda a:nll(np.array([a[0],0,0]),tr),[1]).x[0]
    d0=-np.log(pr(np.array([a0,0,0]),te)[np.arange(te.sum()),y[te]])+np.log(Q[te,y[te]])
    cl=lambda v:(v.mean(),2*np.sqrt((np.bincount(gi[te],v-v.mean(),G)**2).sum())/len(v))
    print('tränad parameter',t.round(3),'test',te.sum(),'matcher: med texterna mot oddsen %+.5f ± %.5f'%cl(d),'| texternas eget bidrag %+.5f ± %.5f'%cl(d-d0))


if __name__ == "__main__":
    main()
