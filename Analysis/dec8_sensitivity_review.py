"""Internal exploratory sensitivity tests; never changes canonical outputs.
Uses the audited filtered MCAS records and school-coordinate assignments.
Postal vs spatial test is restricted to the original ACS complete-case support.
Broadband scenario test is deterministic, not an uncertainty-adjusted PCA fit.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import KernelDensity
from scipy.special import logsumexp
from prepare_dec8_mbi import F,P,ORDER,PLACE

def read(p):return pd.read_csv(p,dtype={'ZIPCODE':str,'ORG_CODE':str,'SCHID':str,'Actual_intersecting_ZCTA':str},low_memory=False)
def aggregate(rows,key):
    v=rows[rows.SUBJECT.isin(['Math','ELA'])].copy(); out=[]
    for (zip,subject),g in v.groupby([key,'SUBJECT']):
        valid=g.dropna(subset=['M_PLUS_E_CNT','M_PLUS_E_PCT','STU_CNT']);valid=valid[valid.STU_CNT>0]
        part=g.dropna(subset=['STU_PART_PCT','STU_CNT']);part=part[part.STU_CNT>0]
        out.append((zip,subject,100*valid.M_PLUS_E_CNT.sum()/valid.STU_CNT.sum() if len(valid) else np.nan,np.average(part.STU_PART_PCT,weights=part.STU_CNT) if len(part) else np.nan,len(g),g.ORG_CODE.nunique()))
    r=pd.DataFrame(out,columns=['ZIPCODE','subject','M_PLUS_E_PCT_ZIP','STU_PART_PCT_WT','MCAS_rows','Schools']);w=r.pivot(index='ZIPCODE',columns='subject');w.columns=[f'MCAS_{subject}_{measure}' for measure,subject in w.columns];return w

def main(root,out,filtered):
    base=root/'final_results_2024';prev=base/'post_nov16_followup';audit=base/'data_validation_audit';out.mkdir(parents=True,exist_ok=True)
    d=read(prev/'16_nov16_followup_enriched_411.csv').set_index('ZIPCODE').sort_index();s=read(audit/'10_school_point_polygon_audit.csv');u=read(audit/'12_acs_feature_uncertainty.csv');m=read(filtered)
    assert len(m)==9805 and m.ORG_CODE.nunique()==1346 and m.SY.eq(2024).all();assert len(s)==1309 and s.SCHID.is_unique
    assert s.ZIPCODE.str.fullmatch(r'\d{5}').all() and s.Actual_intersecting_ZCTA.str.fullmatch(r'\d{5}').all(), 'Ambiguous or absent polygon assignment: manually review instead of guessing.'
    a=m.merge(s[['SCHID','ZIPCODE','Actual_intersecting_ZCTA','Point_in_assigned_ZCTA']],left_on='ORG_CODE',right_on='SCHID',how='inner',validate='many_to_one');assert len(a)==9551
    post=aggregate(a,'ZIPCODE'); spatial=aggregate(a,'Actual_intersecting_ZCTA'); edu=F[6:];assert np.allclose(post.loc[d.index,edu],d[edu],rtol=1e-9,atol=1e-9), 'Postal baseline does not reproduce committed model; stop.'
    bad=a.loc[a.ZIPCODE.ne(a.Actual_intersecting_ZCTA)]; assert bad.ORG_CODE.nunique()==45
    school=bad.groupby(['ORG_CODE','ORG_NAME','ZIPCODE','Actual_intersecting_ZCTA']).agg(MCAS_rows=('SUBJECT','size'),student_test_record_counts=('STU_CNT','sum')).reset_index();school.to_csv(out/'01_school_geography_impact.csv',index=False)
    postal_complete=set(post.dropna(subset=edu).index); spatial_complete=set(spatial.dropna(subset=edu).index); common=sorted(set(d.index)&spatial_complete); lost=sorted(set(d.index)-spatial_complete); new=sorted(spatial_complete-set(d.index));
    p=d.loc[common,F].copy(); q=p.copy();q[edu]=spatial.loc[common,edu]; diff=q[edu]-p[edu];
    change=pd.DataFrame(index=sorted(set(post.index)|set(spatial.index)));change['in_original_model']=change.index.isin(d.index);change['spatial_education_complete']=change.index.isin(spatial_complete)
    for col in edu:change[f'postal_{col}']=post[col];change[f'spatial_{col}']=spatial[col];change[f'delta_{col}']=change[f'spatial_{col}']-change[f'postal_{col}']
    change.to_csv(out/'02_postal_spatial_education_changes.csv',index_label='ZIPCODE')
    # Common support refits isolate geography from a changing sample; no new ACS joins.
    def refit(x):
        X=StandardScaler().fit_transform(x);pca=PCA(n_components=3).fit(X);Z=pca.transform(X);scores=-KernelDensity(bandwidth=.625).fit(Z).score_samples(Z);r=pd.Series(scores,index=x.index).rank(pct=True,method='average');lab={k:KMeans(n_clusters=k,random_state=42,n_init=50).fit_predict(Z) for k in [3,5,10]};return pca,Z,r,lab
    pp,px,pr,pl=refit(p);qp,qx,qr,ql=refit(q); result=pd.DataFrame({'Postal_outlier_percentile_common_refit':pr,'Spatial_outlier_percentile_common_refit':qr});result['Postal_flag']=pr>=.975;result['Spatial_flag']=qr>=.975
    for k in [3,5,10]:result[f'Postal_k{k}']=pl[k];result[f'Spatial_k{k}']=ql[k]
    result.to_csv(out/'03_common_support_refit.csv',index_label='ZIPCODE')
    comp=pd.DataFrame({'k':[3,5,10],'ARI':[adjusted_rand_score(pl[k],ql[k]) for k in [3,5,10]],'Postal_silhouette':[silhouette_score(px,pl[k]) for k in [3,5,10]],'Spatial_silhouette':[silhouette_score(qx,ql[k]) for k in [3,5,10]]});comp.to_csv(out/'04_common_support_cluster_comparison.csv',index=False)
    cases=change.reindex(ORDER).join(result);cases.to_csv(out/'05_case_geography_sensitivity.csv',index_label='ZIPCODE')
    summary={'matched_rows':len(a),'flagged_school_IDs':bad.ORG_CODE.nunique(),'flagged_MCAS_rows_all_subjects':len(bad),'flagged_MCAS_rows_Math_ELA':bad.SUBJECT.isin(['Math','ELA']).sum(),'postal_complete_education_ZIPs':len(postal_complete),'spatial_complete_education_ZCTAs':len(spatial_complete),'original_model_n':len(d),'common_support_n':len(common),'original_model_ZIPs_lost':'; '.join(lost),'spatial_complete_outside_original_411':'; '.join(new),'common_ZCTAs_with_any_education_change':int(diff.abs().gt(1e-8).any(axis=1).sum()),'postal_refit_first3_variance':pp.explained_variance_ratio_.sum(),'spatial_refit_first3_variance':qp.explained_variance_ratio_.sum(),'postal_flag_count':int(result.Postal_flag.sum()),'spatial_flag_count':int(result.Spatial_flag.sum()),'flag_overlap':int((result.Postal_flag&result.Spatial_flag).sum())};pd.DataFrame(summary.items(),columns=['metric','value']).to_csv(out/'00_spatial_sensitivity_summary.csv',index=False)
    # Broadband scenarios: adjust the other mutually exclusive categories in proportion to their baseline shares.
    # This preserves the accounting relationship, but is not a joint confidence region or Monte Carlo model.
    loads=pd.read_csv(prev/'00b_participation_10_feature_pca_loadings.csv').set_index('Feature').loc[F,['PC1','PC2','PC3']].to_numpy();mu=d[F].mean();sd=d[F].std(ddof=0); orig=(d[F]-mu)/sd; assert np.allclose(orig.to_numpy()@loads,d[P],atol=1e-6); xyz=d[P].to_numpy(); h=.625; logkern=-np.sum((xyz[:,None,:]-xyz[None,:,:])**2,axis=2)/(2*h*h); np.fill_diagonal(logkern,-np.inf); base_scores=-logsumexp(logkern,axis=1)+np.log(len(d)-1)+3*np.log(h)+1.5*np.log(2*np.pi); b=u[u.Feature.eq('Broadband_Rate')].set_index('ZIPCODE');rows=[]
    for zip in ORDER:
        r=d.loc[zip,F].astype(float); old=r[F[0]];lo=b.loc[zip,'CI90_lower'];hi=b.loc[zip,'CI90_upper']; kde=KernelDensity(bandwidth=.625).fit(d.drop(index=zip)[P].to_numpy())
        scenarios=[('lower broadband endpoint',lo),('observed point estimate',old),('upper broadband endpoint',hi)]
        if zip=='01434': scenarios.extend([('Ayer-like broadband scenario',float(d.loc['01432',F[0]])),('Shirley-like broadband scenario',float(d.loc['01464',F[0]]))])
        for label,v in scenarios:
            x=r.copy();x[F[0]]=v; ratio=(1-v)/(1-old);x[F[1]]=r[F[1]]*ratio;x[F[2]]=r[F[2]]*ratio; z=(((x-mu)/sd).to_numpy()@loads).reshape(1,-1); score=float(-kde.score_samples(z)[0]); pct=float(np.mean(base_scores<=score+1e-10));dist={}
            for k in [3,5,10]:
                centers=d.groupby(f'K{k}_3PC')[P].mean(); distances=np.linalg.norm(centers.to_numpy()-z,axis=1);dist[f'nearest_original_k{k}']=centers.index[distances.argmin()];dist[f'nearest_distance_k{k}']=distances.min()
            rows.append({'ZIPCODE':zip,'place':PLACE[zip],'scenario':label,'Broadband_rate':v,'No_computer_rate_assumed':x[F[1]],'Computer_no_internet_rate_assumed':x[F[2]],'LOO_KDE_score_fixed_reference':score,'Percentile_against_original_LOO_scores':pct,**dist})
    pd.DataFrame(rows).to_csv(out/'06_broadband_endpoint_stress_test.csv',index=False)
    print(pd.DataFrame(summary.items(),columns=['metric','value']).to_string(index=False));print(comp.to_string(index=False));print(pd.DataFrame(rows).query("ZIPCODE=='01434'")[['scenario','Broadband_rate','Percentile_against_original_LOO_scores','nearest_original_k10']].to_string(index=False));print('Wrote separate sensitivity outputs:',out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--output',type=Path);p.add_argument('--filtered-mcas',type=Path);a=p.parse_args();candidates=[a.root/'mcas_zip_outputs_2024_corrected_test/mcas_filtered_before_zip_merge.csv',Path.home()/'Desktop/digital_divide_archive_2026-11-29/test_outputs/mcas_zip_outputs_2024_corrected_test/mcas_filtered_before_zip_merge.csv',a.root/'mcas_filtered_before_zip_merge.csv'];m=a.filtered_mcas or next((v for v in candidates if v.is_file()),None)
    if m is None:raise SystemExit('Supply --filtered-mcas with the validated filtered MCAS CSV')
    main(a.root,a.output or a.root/'final_results_2024/dec8_sensitivity_review',m)
