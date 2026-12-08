"""Read-only analysis of committed Nov 16 outputs; writes a separate review directory.
Run from Analysis: python post_dec7_mbi_review.py
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

parser=argparse.ArgumentParser()
parser.add_argument('--root', type=Path, default=Path('.'))
parser.add_argument('--output', type=Path, default=Path('final_results_2024/dec7_mbi_review'))
a=parser.parse_args(); root=a.root; out=a.output; out.mkdir(parents=True,exist_ok=True)
base=root/'final_results_2024'
def read(p): return pd.read_csv(p,dtype={'ZIPCODE':str})
m=read(base/'data_corrected/master_acs_mcas_2024_corrected_412.csv')
p=read(base/'data_corrected/primary_analysis_C_math_ela_attainment_corrected_411.csv')
d=read(base/'post_nov16_followup/16_nov16_followup_enriched_411.csv')
f=['Broadband_Rate','No_Computer_Rate','Computer_No_Internet_Rate','ACS_Median_Family_Income','Low_Income_Share_lt25k','High_Income_Share_150k_plus','MCAS_Math_M_PLUS_E_PCT_ZIP','MCAS_ELA_M_PLUS_E_PCT_ZIP','MCAS_Math_STU_PART_PCT_WT','MCAS_ELA_STU_PART_PCT_WT']
labels=['Broadband','No computer','Computer, no internet','Median family income','Family income <25k','Family income >=150k','Math attainment','ELA attainment','Math participation','ELA participation']
pcs=['PC1_Participation','PC2_Participation','PC3_Participation']
checks=[]
def check(name, ok): checks.append((name,bool(ok)))
for name,x in [('master',m),('primary',p),('enriched',d)]:
    check(name+' unique five-digit ZIP',x.ZIPCODE.is_unique and x.ZIPCODE.str.fullmatch(r'\d{5}').all())
    check(name+' ZCTA name agrees',x.NAME.eq('ZCTA5 '+x.ZIPCODE).all())
check('master 412 rows',len(m)==412); check('primary 411 rows',len(p)==411);check('master-only ZIP is 02111',set(m.ZIPCODE)-set(p.ZIPCODE)=={'02111'});check('enriched ZIPs equal primary',set(d.ZIPCODE)==set(p.ZIPCODE))
for name,x in [('primary',p),('enriched',d)]:
    check(name+' features finite',np.isfinite(x[f].to_numpy(dtype=float)).all());check(name+' coordinates finite',np.isfinite(x[['Latitude','Longitude']].to_numpy(dtype=float)).all())
    check(name+' rates bounded',x[[f[i] for i in [0,1,2,4,5]]].apply(lambda s:s.between(0,1)).all().all());check(name+' MCAS percentages bounded',x[f[6:]].apply(lambda s:s.between(0,100)).all().all())
for name,x in [('master',m),('enriched',d)]:
    check(name+' matches primary feature values',np.allclose(p.set_index('ZIPCODE')[f],x.set_index('ZIPCODE').loc[p.ZIPCODE,f],rtol=1e-10,atol=1e-10))
for col,num,den,scale in [('Broadband_Rate','ACS_Broadband_Subscription','ACS_Total_Households',1),('No_Computer_Rate','ACS_No_Computer','ACS_Total_Households',1),('Computer_No_Internet_Rate','ACS_Computer_No_Internet_Subscription','ACS_Total_Households',1)]+[(f'MCAS_{s}_M_PLUS_E_PCT_ZIP',f'MCAS_{s}_M_PLUS_E_CNT_SUM',f'MCAS_{s}_STU_CNT_SUM_FOR_ME_PCT',100) for s in ['Math','ELA']]:
    check(col+' count formula',np.allclose(p[col],scale*p[num]/p[den]))
pd.DataFrame(checks,columns=['check','passed']).to_csv(out/'01_data_checks.csv',index=False)
print(pd.DataFrame(checks,columns=['check','passed']).to_string(index=False))
if not all(v for _,v in checks): raise SystemExit('Audit failed; inspect before modeling.')
print('Master contains coordinate columns:',all(c in m for c in ['Latitude','Longitude']))
z=(d[f]-d[f].mean())/d[f].std(ddof=0); flags=d.PCA_KDE_OutlierPercentile>=.975
profiles=[]
for k in [3,5,10]:
    c=f'K{k}_3PC'; g=d.groupby(c); means=g[f].mean(); sizes=g.size(); profiles.append(means.assign(N=sizes,k=k).rename_axis('Cluster').reset_index())
    zm=z.groupby(d[c]).mean(); fig,ax=plt.subplots(figsize=(13,max(4,k*.65)))
    im=ax.imshow(zm,cmap='RdBu_r',vmin=-3,vmax=3,aspect='auto');ax.set_xticks(range(len(f)),labels,rotation=40,ha='right');ax.set_yticks(range(len(zm)),[f'C{i} (n={sizes[i]})' for i in zm.index]);ax.set_title(f'k={k}: average standardized original features');fig.colorbar(im,ax=ax,label='Mean statewide z-score (color clipped at ±3)');fig.tight_layout();fig.savefig(out/f'02_k{k}_feature_heatmap.png',dpi=180);plt.close(fig)
    centroid=g[pcs].transform('mean'); dist=np.linalg.norm(d[pcs].to_numpy()-centroid.to_numpy(),axis=1);d[f'K{k}_centroid_distance']=dist;d[f'K{k}_within_cluster_percentile']=d.groupby(c)[f'K{k}_centroid_distance'].rank(pct=True);d[f'K{k}_cluster_size']=d[c].map(sizes)
    fig,ax=plt.subplots(figsize=(9,6))
    for i,h in g: ax.scatter(h.PC1_Participation,h.PC3_Participation,s=18,alpha=.65,label=f'C{i} (n={len(h)})')
    o=d.loc[flags];ax.scatter(o.PC1_Participation,o.PC3_Participation,facecolors='none',edgecolors='black',s=90,linewidths=1.2,label='KDE top 2.5%');ax.set(xlabel='PC1',ylabel='PC3',title=f'k={k}: PC1 vs PC3 with global KDE flags');ax.legend(fontsize=8,ncol=2);fig.tight_layout();fig.savefig(out/f'03_k{k}_pc1_pc3_kde.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,6))
    for i,h in g: ax.scatter(h.Longitude,h.Latitude,s=20,alpha=.7,label=f'C{i} (n={len(h)})')
    ax.scatter(o.Longitude,o.Latitude,facecolors='none',edgecolors='black',s=85,label='KDE top 2.5%');ax.set(xlabel='Longitude',ylabel='Latitude',title=f'k={k}: ZCTA representative points and KDE flags');ax.set_aspect(1/np.cos(np.deg2rad(d.Latitude.mean())));ax.legend(fontsize=8,ncol=2);fig.tight_layout();fig.savefig(out/f'04_k{k}_location_points.png',dpi=180);plt.close(fig)
pd.concat(profiles,ignore_index=True).to_csv(out/'02_cluster_profiles_all_features.csv',index=False)
cols=['ZIPCODE','Display_Place','ACS_Total_Households','ACS_Total_Families']+f+pcs+['Digital_Access_Residual','PCA_KDE_OutlierPercentile','Dominant_PC_Axis']+[f'K{k}_{x}' for k in [3,5,10] for x in ['3PC','centroid_distance','within_cluster_percentile','cluster_size']]
d.loc[flags,cols].sort_values('PCA_KDE_OutlierPercentile',ascending=False).to_csv(out/'05_kde_cluster_comparison.csv',index=False)
# All observations available for threshold sensitivity; singleton percentile has no local interpretation.
d[cols].to_csv(out/'06_all_zip_cluster_distances.csv',index=False)
cases=['01434','01432','01464','01105','01022','01840','02032','02673','01301','01370','02116']
d.set_index('ZIPCODE').loc[cases].reset_index()[cols].to_csv(out/'07_case_studies.csv',index=False)
fig,ax=plt.subplots(figsize=(13,7));zz=z.set_axis(d.ZIPCODE).loc[cases];im=ax.imshow(zz,cmap='RdBu_r',aspect='auto',vmin=-3,vmax=3);ax.set_xticks(range(len(f)),labels,rotation=40,ha='right');ax.set_yticks(range(len(cases)),cases);ax.set_title('Selected cases: original features relative to statewide means');fig.colorbar(im,ax=ax,label='Statewide z-score (color clipped at ±3)');fig.tight_layout();fig.savefig(out/'07_case_feature_heatmap.png',dpi=180);plt.close(fig)
print('Review outputs:',out.resolve())
