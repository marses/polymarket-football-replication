import duckdb, numpy as np
from pathlib import Path

def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "REPLICATION_ROOT").exists():
            return candidate
    raise RuntimeError("REPLICATION_ROOT marker not found")

PANEL = str(_repo_root() / "output/v2/_cache/panel.parquet")
con=duckdb.connect(); con.execute("SET memory_limit='2GB'; SET threads=4")
# club-window fixture rows with non-null resolved profit
df=con.execute(f"""
WITH p AS (SELECT proxy_wallet w, CASE WHEN kickoff_month<='2026-05' THEN 'e' WHEN kickoff_month>='2026-08' THEN 'l' END win,
  resolved_pnl net, gross_pnl gross FROM '{PANEL}' WHERE resolved_pnl IS NOT NULL),
q AS (SELECT * FROM p WHERE win IS NOT NULL),
c AS (SELECT w, count(*) FILTER (WHERE win='e') ne, count(*) FILTER (WHERE win='l') nl FROM q GROUP BY 1 HAVING ne>=50 AND nl>=50)
SELECT q.w, q.win, q.net, q.gross, c.ne, c.nl FROM q JOIN c USING (w) ORDER BY q.w, q.win""").fetchdf()
print('rows',len(df),'wallets',df.w.nunique())
def d3(a):  # rows: draws; drop-3 sum
    if a.shape[1]<=3: return np.zeros(a.shape[0])
    top=np.partition(a,-3,axis=1)[:,-3:].sum(1)
    return a.sum(1)-top
rng=np.random.default_rng(20261111); D=1000
floors=[50,100,150,200,250,300,350,400,500]
res={k:{f:np.zeros(D,int) for f in floors} for k in ['net','gross']}
obs={k:{f:0 for f in floors} for k in ['net','gross']}
for w,g in df.groupby('w',sort=False):
    ne=int(g['ne'].iloc[0]); nl=int(g['nl'].iloc[0]); m=min(ne,nl)
    for k in ['net','gross']:
        e=g.loc[g.win=='e',k].to_numpy(); l=g.loc[g.win=='l',k].to_numpy()
        ok=(d3(e[None])[0]>0) and (d3(l[None])[0]>0)
        allv=np.concatenate([e,l]); n=len(allv)
        keys=rng.random((D,n)); idx=np.argsort(keys,axis=1); sh=allv[idx]
        surv=(d3(sh[:,:ne])>0)&(d3(sh[:,ne:])>0)
        for f in floors:
            if m>=f:
                obs[k][f]+=int(ok); res[k][f]+=surv
for k in ['net','gross']:
    for f in floors:
        r=res[k][f]; print(k,f,'observed',obs[k][f],'mean',round(r.mean(),2),'2.5-97.5',np.percentile(r,[2.5,97.5]),'share>=obs',round((r>=obs[k][f]).mean(),3))
