#!/usr/bin/env python3
"""Regenerate aggregate F1 and score-shift diagnostics from frozen local artifacts."""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'fraud-a/src'))
from fraud_a.evaluate import classification_at_threshold as classify, threshold_at_f1, threshold_at_fpr

R = ROOT/'runs/f1fpr-rerun-20261202'
F = ROOT/'runs/g2-91-lgbm-20261202.local_predictions'
FM = ROOT/'runs/g2-91-lgbm-20261202/out'
O = ROOT/'results/f1-fpr-20261202'

def matched_threshold(neg, fp_valid, n_valid):
    neg = np.asarray(neg)
    if not len(neg) or n_valid <= 0 or not 0 <= fp_valid <= n_valid:
        raise ValueError('invalid negative counts')
    allowed = fp_valid * len(neg) // n_valid
    if allowed == len(neg): return -np.inf, 0, allowed
    cutoff = np.sort(neg)[::-1][allowed]
    return float(np.nextafter(cutoff, np.inf)), int(np.sum(neg == cutoff)), allowed

def ks(a,b):
    a,b=np.sort(a),np.sort(b)
    if not len(a) or not len(b): return np.nan
    v=np.sort(np.concatenate((a,b)))
    return float(np.max(np.abs(np.searchsorted(a,v,side='right')/len(a)-np.searchsorted(b,v,side='right')/len(b))))

def daily(y,score,time,threshold,rv):
    days=np.floor(np.asarray(time)/86400).astype(int); out=[]
    total_fp=int(np.sum((y==0)&(score>=threshold))); total_n=int(np.sum(y==0)); net=total_fp-rv*total_n
    for day in np.unique(days):
        ix=days==day; neg=ix&(y==0); n=int(neg.sum()); fp=int(np.sum(neg&(score>=threshold))); ex=fp-rv*n
        out.append(dict(day=int(day),n_rows=int(ix.sum()),n_neg=n,fp=fp,fpr=fp/n if n else np.nan,excess_fp=ex,excess_share=ex/net if net>0 else np.nan,partial_day=bool(day==days.min() or day==days.max())))
    return out

def bootstrap(y,a,b,ta,tb,blocks,n_boot=2000,seed=0):
    days=np.unique(blocks); counts=[]
    for d in days:
        ix=blocks==d; yy=y[ix]; aa=a[ix]>=ta; bb=b[ix]>=tb
        counts.append([np.sum(aa&(yy==1)),np.sum(aa&(yy==0)),np.sum(~aa&(yy==1)),np.sum(bb&(yy==1)),np.sum(bb&(yy==0)),np.sum(~bb&(yy==1))])
    counts=np.asarray(counts); rng=np.random.default_rng(seed)
    sums=counts[rng.integers(0,len(days),size=(n_boot,len(days)))].sum(axis=1)
    def f(t,p,n): return np.divide(2*t,2*t+p+n,out=np.zeros_like(t,dtype=float),where=(2*t+p+n)!=0)
    delta=f(*sums[:,:3].T)-f(*sums[:,3:].T)
    return tuple(np.quantile(delta,[.025,.975]))

def quant(a,q):
    return float(np.quantile(a,q,method='inverted_cdf')) if len(a) else np.nan

def main():
    manifest=json.loads((R/'manifest.json').read_text()); det=json.loads((R/'determinism.json').read_text()); events=[json.loads(s) for s in (R/'events.jsonl').read_text().splitlines()]
    oks=[e for e in events if e['kind']=='run_ok']; fails=[e for e in events if e['kind']=='run_fail']
    assert len(oks)==len(det)==15 and not fails and all(d['status']=='PASS' and all(d['exact'].values()) for d in det.values())
    maxdet=max(v for d in det.values() for v in d['max_abs_diff'].values() if v is not None)
    records={}; f1=[]; frozen=[]; shifts=[]; days=[]; features=[]; maxdiff=0.
    paths=sorted((R/'arrays').glob('*.npz')); assert len(paths)==15
    for path in paths:
        run=path.stem; m=json.loads((R/'out'/run/'metrics.json').read_text()); fm=json.loads((FM/run/'metrics.json').read_text()); a=dict(np.load(path)); f=dict(np.load(F/path.name)); arm=m['run']['mode'] if m['run']['feature_set']!='raw' else 'raw'; seed=m['run']['seed']; records[arm,seed]=(a,m)
        for split in ['valid','test']:
            assert len(np.unique(a[split+'_row']))==len(a[split+'_row'])
            assert np.array_equal(a[split+'_block'],np.floor(a[split+'_time']/86400).astype(int))
        assert not np.intersect1d(a['valid_row'],a['test_row']).size
        for key in ['row','y','score','time','block']: assert np.array_equal(a['test_'+key],f[key])
        assert f['threshold']==m['threshold_valid_fpr']==fm['threshold_valid_fpr']
        tv=float(f['threshold']); tf=threshold_at_f1(a['valid_y'],a['valid_score']); assert tf==m['threshold_valid_f1']; assert tv==threshold_at_fpr(a['valid_y'],a['valid_score'],.01)
        y=a['test_y']; s=a['test_score']; common=a['test_time']+86400<=fm['file_end']
        for scope,mask in [('all',np.ones(len(y),bool)),('complete_window',a['test_complete'])]:
            for op,t in [('validation-selected F1 threshold',tf),('validation FPR-1% threshold',tv)]: f1.append(dict(arm=arm,seed=seed,scope=scope,operating_point=op,threshold=t,**classify(y[mask],s[mask],t)))
            # Frozen scope derived exclusively from frozen time and frozen metadata.
            w=max(fm['run']['windows_s'],default=0); maskf=np.ones(len(y),bool) if scope=='all' else f['time']+w<=fm['file_end']
            c=classify(f['y'][maskf],f['score'][maskf],tv); row=dict(arm=arm,seed=seed,scope=scope,operating_point='frozen FPR-1% threshold (validation-derived); test-side only',threshold=tv,**c); frozen.append(row)
            rr=f1[-1]; maxdiff=max(maxdiff,*[abs(c[k]-rr[k]) for k in c if np.isfinite(c[k]) and np.isfinite(rr[k])]); assert all(np.isclose(c[k],rr[k],rtol=0,atol=1e-12,equal_nan=True) for k in c)
        vy=a['valid_y']; vs=a['valid_score']; vn=vs[vy==0]; tn=s[y==0]; cv=classify(vy,vs,tv); ct=classify(y,s,tv); rv=cv['fpr']; mt,ties,allowed=matched_threshold(tn,cv['fp'],len(vn)); cm=classify(y,s,mt); assert cm['fp']<=allowed
        cutoff=np.sort(vn)[::-1][int(np.floor(.01*len(vn)))]; shift=dict(arm=arm,seed=seed,threshold_valid_fpr=tv,valid_fpr=rv,test_fpr=ct['fpr'],valid_fp=cv['fp'],test_fp=ct['fp'],valid_neg=len(vn),test_neg=len(tn),valid_prevalence=vy.mean(),test_prevalence=y.mean(),valid_negative_max=vn.max(),valid_excluded_cutoff=cutoff,valid_cutoff_tie_count=int((vn==cutoff).sum()),matched_threshold=mt,matched_test_fpr=cm['fpr'],matched_allowed_fp=allowed,matched_cutoff_tie_count=ties,ks_negative=ks(vn,tn),ks_positive=ks(vs[vy==1],s[y==1]),common_complete_test_fpr=classify(y[common],s[common],tv)['fpr'])
        for split,yy,ss in [('valid',vy,vs),('test',y,s)]:
            for cl in [0,1]:
                vals=ss[yy==cl]; shift[f'{split}_class{cl}_n']=len(vals)
                for q in [.5,.9,.95,.99,.995,.999]: shift[f'{split}_class{cl}_q{q}']=quant(vals,q)
            dd=daily(yy,ss,a[split+'_time'],tv,rv)
            assert sum(x['fp'] for x in dd)==int(np.sum((yy==0)&(ss>=tv))) and sum(x['n_neg'] for x in dd)==int((yy==0).sum())
            days.extend(dict(arm=arm,seed=seed,split=split,**x) for x in dd)
        shifts.append(shift)
        cols=a['diagnostic_feature_cols'].tolist(); gains=a['gain_importance']; order=np.argsort(-gains,kind='stable')[:min(5,len(gains))]; selected=set(order.tolist())
        # Also include all available neighbor count and aggregate features for coverage patterns.
        selected.update(i for i,c in enumerate(cols) if c.endswith(('_n','_mean','_min')))
        for i in sorted(selected):
            name=cols[i]; v=a['valid_features'][:,i]; validneg=v[vy==0]; finite=validneg[np.isfinite(validneg)]; bounds=np.unique([quant(finite,q) for q in [.5,.9,.99]]) if len(finite) else np.array([])
            for split,yy,ss in [('valid',vy,vs),('test',y,s)]:
                x=a[split+'_features'][:,i]; t=a[split+'_time']; base=yy==0; flag=ss>=tv; bins=np.searchsorted(bounds,x,side='right'); finite_x=np.isfinite(x)
                strata={'all':base,'flagged':base&flag,'near_split_24h':base&(np.abs(t-manifest['split_boundaries']['t2'])<=86400),'near_file_end_24h':base&(t>fm['file_end']-86400),'interior':base&(np.abs(t-manifest['split_boundaries']['t2'])>86400)&(t<=fm['file_end']-86400)}
                if split=='test': strata['common_complete_window']=base&common
                for day in np.unique(t//86400): strata['day_'+str(int(day))]=base&(t//86400==day)
                for group,mask in strata.items():
                    z=x[mask]; zf=z[np.isfinite(z)]; n=len(z); row=dict(arm=arm,seed=seed,split=split,feature=name,gain=float(gains[i]),top5=i in order,group=group,n=n,missing_rate=float(np.mean(~np.isfinite(z))) if n else np.nan,zero_rate=float(np.mean(z==0)) if n else np.nan,cap_rate=float(np.mean(z>= (50 if name.endswith('s_n') else 10))) if n and name.endswith('_n') else np.nan,median=quant(zf,.5),p90=quant(zf,.9),p99=quant(zf,.99),validation_bin_edges='|'.join(map(str,bounds)))
                    for j in range(len(bounds)+1):
                        inbin=mask & finite_x & (bins==j); bn=int(inbin.sum())
                        row[f'validation_bin_{j}_fraction']=float(np.mean(np.searchsorted(bounds,zf,side='right')==j)) if len(zf) else np.nan
                        row[f'validation_bin_{j}_n']=bn; row[f'validation_bin_{j}_fpr']=float(np.mean(flag[inbin])) if bn else np.nan
                    features.append(row)
    assert set(records)=={(a,s) for a in ['raw','pit','pf'] for s in range(5)}
    ref=records['raw',0][0]
    for a,m in records.values():
        for split in ['valid','test']:
            for k in ['row','y','time','block']: assert np.array_equal(a[split+'_'+k],ref[split+'_'+k])
    pairs=[]
    for seed in range(5):
        for scope in ['all','common_complete_window']:
            # Complete window here uses common 24h mask, not raw's zero-window mask.
            mask=np.ones(len(ref['test_y']),bool) if scope=='all' else ref['test_time']+86400<=records['pit',seed][1]['file_end']
            for op,key in [('validation-selected F1 threshold','threshold_valid_f1'),('validation FPR-1% threshold','threshold_valid_fpr')]:
                for aa,bb in [('pit','raw'),('pf','raw'),('pf','pit')]:
                    x,m=records[aa,seed]; z,n=records[bb,seed]; y=x['test_y'][mask]; sa=x['test_score'][mask]; sb=z['test_score'][mask]; ta=m[key]; tb=n[key]; ca=classify(y,sa,ta); cb=classify(y,sb,tb); lo,hi=bootstrap(y,sa,sb,ta,tb,x['test_block'][mask]); pairs.append(dict(seed=seed,scope=scope,operating_point=op,comparison=aa+'-'+bb,f1_a=ca['f1'],f1_b=cb['f1'],difference=ca['f1']-cb['f1'],ci_low=lo,ci_high=hi,n_blocks=len(np.unique(x['test_block'][mask]))))
    for name,rows in [('f1_rerun_by_seed.csv',f1),('f1_paired_diffs.csv',pairs),('f1_frozen_test_side.csv',frozen),('fpr_shift_by_run.csv',shifts),('fpr_shift_daily.csv',days),('fpr_shift_features.csv',features)]: pd.DataFrame(rows).to_csv(O/name,index=False)
    sf=pd.DataFrame(shifts); ff=pd.DataFrame(f1); dd=pd.DataFrame(days); feat=pd.DataFrame(features)
    lines=['# F1 and FPR shift diagnostic','',f'FACT: {len(oks)}/15 runs succeeded, {len(fails)} failed; all determinism reports PASS; maximum recorded absolute discrepancy {maxdet:g}. Direct frozen-versus-rerun classification maximum difference: {maxdiff:g}. Start {manifest["start_kst"]}; end {manifest["end_kst"]}; run seconds sum {sum(e["seconds"] for e in oks):.3f}; revision {manifest["code_revision"]}; LightGBM {manifest["lightgbm"]}.','', 'FACT: Thresholds are selected on validation only; comparisons use all test rows except where identified. F1 depends on prevalence; pf uses future covariates and is retrospective. Bootstrap uses 2,000 shared day-block draws, RNG seed 0 for each comparison, fixed models and thresholds; intervals are conditional and do not pool seeds.','', '| Arm | Validation FPR range | Test FPR range | Common complete-window test FPR range | F1 at validation F1 threshold range | F1 at validation FPR threshold range |','|---|---:|---:|---:|---:|---:|']
    def rg(x): return f'{x.min():.5f}–{x.max():.5f}'
    for arm in ['raw','pit','pf']:
        x=sf[sf.arm==arm]; z=ff[(ff.arm==arm)&(ff.scope=='all')]; lines.append(f'| {arm} | {rg(x.valid_fpr)} | {rg(x.test_fpr)} | {rg(x.common_complete_test_fpr)} | {rg(z[z.operating_point=="validation-selected F1 threshold"].f1)} | {rg(z[z.operating_point=="validation FPR-1% threshold"].f1)} |')
    lines += ['', 'FACT: The quantile-matched test threshold uses test negative labels and is retrospective; its FPR is constrained by construction. Score quantiles use the inverse empirical CDF. Day is floor(time/86400); first and last days of each split are marked partial, conservatively. Signed excess shares can be negative or exceed one. CSVs contain per-run and day-level values.','', '## Evidence and limits','', '**(a) Temporal drift.** FACT: The table above and per-run quantiles show the validation and test negative-tail differences.']
    for arm in ['raw','pit','pf']:
        x=sf[sf.arm==arm]; lines.append(f'FACT: {arm} negative p99 ranges {rg(x["valid_class0_q0.99"])} on validation and {rg(x["test_class0_q0.99"])} on test.')
        d=dd[(dd.arm==arm)&(dd.split=='test')]; n=d.groupby('seed').apply(lambda g: (g.fpr>sf[(sf.arm==arm)&(sf.seed==g.name)].valid_fpr.iloc[0]).sum(),include_groups=False); lines.append(f'FACT: {arm} has {int(n.min())}–{int(n.max())} test days per seed above its validation baseline (including partial days).')
        top=[]; top_counts=[]; nets=[]
        for seed in range(5):
            g=d[d.seed==seed]; total=g.excess_fp.sum()
            if total>0:
                count=g.nlargest(3,'excess_fp').excess_fp.sum(); top.append(count/total); top_counts.append(count); nets.append(total)
        if top: lines.append(f'FACT: {arm} three largest daily signed excess counts sum to {min(top):.2%}–{max(top):.2%} of net excess across seeds; top-three signed excess is {min(top_counts):.2f}–{max(top_counts):.2f} FP and net excess is {min(nets):.2f}–{max(nets):.2f} FP. Shares can exceed 100% when other days have deficits.')
    lines.append('FACT: For raw seed 1, the top three days sum to 39.18 signed excess FP over 5.37 net excess FP (729.67%); deficits on other days inflate the share.')
    lines += ['INFERENCE: Pit and pf have many elevated days, but most net excess is concentrated in a few days. Raw net excess is small (about 5–57 FP); many slightly elevated days do not imply a large sustained shift. Elevated upper tails are consistent with temporal score drift; they do not establish its cause or probability miscalibration. NOT established: a causal time effect or the origin of any shift.','', '**(b) Validation reuse for early stopping.** FACT: The same validation split selects early stopping and the FPR and F1 thresholds; validation FPR itself is shown above. INFERENCE: Reuse could contribute to the gap. NOT established: its contribution; the optional disjoint early-stopping/calibration fit was not run, so its contribution remains untested.','', '**(c) Neighbor coverage and feature composition.** FACT: fpr_shift_features.csv gives gain-ranked feature distributions, missingness, zero and cap rates and validation-defined bins by split, flagged status, day and edge proximity. Common 24-hour complete-window FPRs are above. Aggregate missingness does not identify missing input keys; capped counts may reflect algorithmic caps, not true neighborhood sizes. INFERENCE: Composition differences or enrichment may contribute. NOT established: causality; the saved feature subset cannot identify missing source keys or actual uncapped neighbor counts.','', '**(d) Bug.** FACT: All 15 reruns reproduce frozen test scores, the stored validation-FPR threshold, and compared test metrics exactly; other exact checks are recorded in determinism.json; this script checks split alignment, disjointness and day totals. INFERENCE: Reproduction reduces concern about discrepancies between these two executions. NOT established: absence of a shared split, feature construction, neighbor-membership, label-leakage or scoring bug; independent sample recomputation was not performed.','', 'Complete-window table scopes reproduce each run’s stored scope: raw uses its zero-second window and link arms use 24 hours. Paired common_complete_window contrasts use the common 24-hour mask to preserve row alignment. Feature bin fractions are conditional on nonmissing values; per-relation count cap is 10 and union cap 50. Edge strata overlap with other groups. No inference is made for G2 hypothesis decisions.']
    for arm in ['pit','pf']:
        x=feat[(feat.arm==arm)&(feat.seed==0)&(feat.group=='all') & feat.feature.str.endswith('s_n')]
        v=x[x.split=='valid'].iloc[0]; t=x[x.split=='test'].iloc[0]
        lines.append(f'FACT: For {arm} seed 0, union zero-neighbor rates are {v.zero_rate:.4%} validation and {t.zero_rate:.4%} test; union count-at-cap rates are {v.cap_rate:.4%} and {t.cap_rate:.4%}, respectively. Other seeds and flagged subsets are tabulated.')
    lines.append('NOT established: these marginal coverage rates explain the FPR gap; the per-bin rates are descriptive and may be sparse.')
    (O/'fpr_shift_summary.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[:13])); print('maxdiff',maxdiff)
if __name__=='__main__': main()
