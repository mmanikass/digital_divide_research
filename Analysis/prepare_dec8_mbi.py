"""MBI-facing visuals + internal 3D diagnostics. Read-only inputs; no model refit.
Run from Analysis: python prepare_dec8_mbi.py
Requires numpy, pandas, matplotlib, plotly. HTML includes Plotly JS (offline).
"""
from pathlib import Path
import argparse, html
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
import plotly.graph_objects as go
from plotly.subplots import make_subplots

F=['Broadband_Rate','No_Computer_Rate','Computer_No_Internet_Rate','ACS_Median_Family_Income','Low_Income_Share_lt25k','High_Income_Share_150k_plus','MCAS_Math_M_PLUS_E_PCT_ZIP','MCAS_ELA_M_PLUS_E_PCT_ZIP','MCAS_Math_STU_PART_PCT_WT','MCAS_ELA_STU_PART_PCT_WT']
L=['Broadband subscription','No computer','Computer without internet','Median family income','Families under $25k','Families $150k or more','Math attainment','ELA attainment','Math participation','ELA participation']
P=['PC1_Participation','PC2_Participation','PC3_Participation']
AX=['PC1: income, access, attainment (53.4%)','PC2: test participation (15.4%)','PC3: secondary access contrast (11.3%)']
NAMES={3:{0:'Higher income, access & attainment',1:'Intermediate income, access & attainment',2:'Lower income, access & attainment'},5:{2:'Highest income, access & attainment',0:'Upper-middle income, access & attainment',1:'Lower-middle income, access & attainment',4:'Lowest income, access & attainment',3:'Unusually low test participation'}}
COLORS={3:{0:'#276b9b',1:'#e1ad49',2:'#b95040'},5:{2:'#276b9b',0:'#55a4a4',1:'#e1ad49',4:'#b95040',3:'#8059a0'}}
ORDER=['01434','01105','01103','01107','01840','01022','02032','02673','01301','01370','02116']
WHY={'01434':'High family income and relatively strong postal-ZIP attainment; low estimated broadband has unusually large uncertainty. Attainment is geography-sensitive.', '01105':'Low income, broadband subscription, device access and attainment.', '01103':'Low broadband and income; attainment is relatively strong within the lower-resource group.', '01107':'Low broadband, income and attainment.', '01840':'Low broadband subscription and very low attainment.', '01022':'Low broadband subscription but comparatively strong attainment within the lower-resource group.', '02032':'High broadband and income, but low test participation and intermediate attainment.', '02673':'Exceptionally low ELA participation (65%); Math participation is much higher.', '01301':'Low participation in both subjects, with low attainment.', '01370':'Relatively low participation; broadband subscription is not especially low.', '02116':'Very high reported family income, low postal-ZIP attainment and low ELA participation; income is top-coded and the outlier is geography-sensitive.'}
PLACE={'01434':'Devens','01105':'Springfield','01103':'Springfield','01107':'Springfield','01840':'Lawrence','01022':'Chicopee','02032':'East Walpole','02673':'West Yarmouth','01301':'Greenfield','01370':'Buckland / Shelburne','02116':'Boston','01432':'Ayer','01464':'Shirley'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.facecolor':'#f8fafc','axes.labelcolor':'#344256','xtick.color':'#526174','ytick.color':'#526174','text.color':'#172b45'})

def read(p): return pd.read_csv(p,dtype={'ZIPCODE':str,'SCHID':str,'Actual_intersecting_ZCTA':str})
def write_html(fig,path): fig.write_html(str(path),include_plotlyjs=True,full_html=True,config={'displaylogo':False,'responsive':True})
def name(k,c): return NAMES.get(k,{}).get(int(c),f'Group {int(c)}')
def fmt(v,i):
    if i==3: return '$250,000+' if v>=250001 else f'${v:,.0f}'
    return f'{v*(100 if i in (0,1,2,4,5) else 1):.1f}%'

def run(root,out):
    base=root/'final_results_2024'; prev=base/'post_nov16_followup'; audit=base/'data_validation_audit'; ext=out/'MBI_share'; tech=out/'Gerber_technical'; ext.mkdir(parents=True,exist_ok=True);tech.mkdir(parents=True,exist_ok=True)
    d=read(prev/'16_nov16_followup_enriched_411.csv').sort_values('ZIPCODE').reset_index(drop=True); u=read(audit/'12_acs_feature_uncertainty.csv'); s=read(audit/'10_school_point_polygon_audit.csv'); loads=pd.read_csv(prev/'00b_participation_10_feature_pca_loadings.csv').set_index('Feature').loc[F,['PC1','PC2','PC3']]
    assert len(d)==411 and d.ZIPCODE.is_unique and d.ZIPCODE.str.fullmatch(r'\d{5}').all()
    assert np.isfinite(d[F+P+['Latitude','Longitude','PCA_KDE_OutlierPercentile']]).all().all()
    assert len(u)==2466 and not u.duplicated(['ZIPCODE','Feature']).any() and u.Estimate_agrees.all()
    for feature,g in u.groupby('Feature'): assert np.allclose(d.set_index('ZIPCODE').loc[g.ZIPCODE,feature],g.Committed_estimate)
    b=u[u.Feature.eq('Broadband_Rate')].set_index('ZIPCODE'); d['BB_MOE']=d.ZIPCODE.map(b.MOE90)*100;d['BB_lo']=d.ZIPCODE.map(b.CI90_lower)*100;d['BB_hi']=d.ZIPCODE.map(b.CI90_upper)*100
    assert d.BB_MOE.notna().all(); d['Flag']=d.PCA_KDE_OutlierPercentile.ge(.975); assert set(d.loc[d.Flag,'ZIPCODE'])==set(ORDER), 'Outlier set differs: review before sharing.'
    assert d.groupby('K3_3PC').size().to_dict()=={0:127,1:208,2:76}; assert d.groupby('K5_3PC').size().to_dict()=={0:151,1:124,2:87,3:3,4:46}
    # Never infer that a spatial difference is an invalid mailing ZIP.
    bad=s.loc[~s.Point_in_assigned_ZCTA].copy(); assert len(bad)==45
    d['Postal_flags']=d.ZIPCODE.map(bad.groupby('ZIPCODE').size()).fillna(0).astype(int)
    incoming=bad.assign(Actual_intersecting_ZCTA=bad.Actual_intersecting_ZCTA.fillna('').str.split(' | ',regex=False)).explode('Actual_intersecting_ZCTA')
    d['Spatial_incoming_flags']=d.ZIPCODE.map(incoming.groupby('Actual_intersecting_ZCTA').size()).fillna(0).astype(int)
    d['Place']=d.Display_Place.fillna('').str.title();d['Place']=[PLACE.get(z,p) for z,p in zip(d.ZIPCODE,d.Place)]
    for k in [3,5,10]:
        c=f'K{k}_3PC'; d[f'N{k}']=d[c].map(d[c].value_counts()); d[f'D{k}']=np.linalg.norm(d[P]-d.groupby(c)[P].transform('mean'),axis=1);d[f'R{k}']=d.groupby(c)[f'D{k}'].rank(pct=True)
    d['Case_note']=d.ZIPCODE.map(WHY).fillna('')
    def hover(r,k=None,technical=False):
        lines=[f'<b>{r.ZIPCODE} · {html.escape(r.Place)}</b>']
        if k: lines.append(html.escape(name(k,r[f'K{k}_3PC']))+f' (n={r[f"N{k}"]})')
        if r.Flag: lines.append('<b>Unusual overall profile</b>')
        lines += [f'{html.escape(l)}: {fmt(r[f],i)}' for i,(f,l) in enumerate(zip(F,L))]
        lines += [f'Broadband margin of error: ±{r.BB_MOE:.2f} percentage points',f'Approx. 90% interval: {r.BB_lo:.1f}–{r.BB_hi:.1f}%']
        if r.Postal_flags or r.Spatial_incoming_flags: lines.append(f'Geographic review flags: {r.Postal_flags} recorded here; {r.Spatial_incoming_flags} spatially here')
        if technical:
            lines += [f'Global outlier percentile: {100*r.PCA_KDE_OutlierPercentile:.2f}%',f'PC scores: {r[P[0]]:.2f}, {r[P[1]]:.2f}, {r[P[2]]:.2f}']
            if k: lines += [f'Centroid distance: {r[f"D{k}"]:.2f}',f'Within-group distance percentile: {100*r[f"R{k}"]:.1f}%'+(' (singleton; not meaningful)' if r[f'N{k}']==1 else '')]
        if r.Case_note: lines.append(html.escape(r.Case_note))
        return '<br>'.join(lines)
    flags=d[d.Flag]; cases=d.set_index('ZIPCODE').loc[ORDER].reset_index()
    xl=(-73.48,-69.83);yl=(41.14,42.99)
    def draw_map(ax,k):
        for c,label in NAMES[k].items():
            g=d[d[f'K{k}_3PC'].eq(c)];ax.scatter(g.Longitude,g.Latitude,s=24,c=COLORS[k][c],alpha=.85,edgecolors='white',linewidths=.22,label=f'{label} ({len(g)})',zorder=2)
        ax.scatter(flags.Longitude,flags.Latitude,s=118,facecolors='none',edgecolors='#18212d',linewidths=1.4,label='Unusual overall profile (11)',zorder=3)
        ax.set(xlim=xl,ylim=yl,xlabel='Longitude',ylabel='Latitude');ax.set_aspect(1/np.cos(np.deg2rad(d.Latitude.mean())));ax.grid(alpha=.2);ax.set_title(f'{k} groups of similar areas',loc='left',fontsize=15,fontweight='bold',pad=12)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.16),frameon=False,fontsize=9,markerscale=.9,ncol=1)
    note='Each dot = one school-linked Census ZIP Code Tabulation Area (ZCTA) representative point, not a service boundary. Rings = the same 11 unusual profiles across both maps.\nGroups use ten measures of household income, internet/device access, school attainment and test participation. Labels summarize group averages, not every area.'
    for k in [3,5]:
        fig,ax=plt.subplots(figsize=(9,6.9));fig.subplots_adjust(top=.86,bottom=.39,left=.09,right=.97);fig.suptitle('Massachusetts | Income, digital access and school outcomes',x=.09,ha='left',fontsize=16,fontweight='bold');draw_map(ax,k);fig.text(.09,.025,note.replace(' across both maps',''),fontsize=8.1,va='bottom');fig.savefig(ext/f'0{1 if k==3 else 2}_map_{k}_groups.png',dpi=200,bbox_inches='tight',pad_inches=.24);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(14,7.6));fig.subplots_adjust(left=.055,right=.98,bottom=.37,top=.85,wspace=.13);fig.suptitle('Massachusetts | Comparing three and five groups',x=.055,ha='left',fontsize=20,fontweight='bold');fig.text(.055,.91,'411 school-linked areas · 2024 school outcomes (postal-ZIP baseline) and 2020–2024 ACS estimates',fontsize=11,color='#526174');
    for ax,k in zip(axs,[3,5]):draw_map(ax,k)
    fig.text(.055,.025,note,fontsize=9,va='bottom');fig.savefig(ext/'01_maps_side_by_side.png',dpi=200,bbox_inches='tight',pad_inches=.22);plt.close(fig)
    # Interactive comparison: common scale, linked axes, same flags.
    fig=make_subplots(rows=1,cols=2,subplot_titles=('Three groups','Five groups'),horizontal_spacing=.08)
    for j,k in enumerate([3,5],1):
        for c,label in NAMES[k].items():
            g=d[d[f'K{k}_3PC'].eq(c)];fig.add_trace(go.Scatter(x=g.Longitude,y=g.Latitude,mode='markers',name=f'{k}: {label} ({len(g)})',legendgroup=str(k),marker=dict(size=7,color=COLORS[k][c],opacity=.85),text=[hover(r,k) for _,r in g.iterrows()],hovertemplate='%{text}<extra></extra>'),row=1,col=j)
        fig.add_trace(go.Scatter(x=flags.Longitude,y=flags.Latitude,mode='markers',name=f'{k}: unusual overall profile',marker=dict(size=15,symbol='circle-open',color='#18212d',line=dict(width=2)),text=[hover(r,k) for _,r in flags.iterrows()],hovertemplate='%{text}<extra></extra>'),row=1,col=j)
        fig.update_xaxes(range=list(xl),title_text='Longitude',row=1,col=j);fig.update_yaxes(range=list(yl),title_text='Latitude',scaleanchor='x' if j==1 else 'x2',scaleratio=1/np.cos(np.deg2rad(d.Latitude.mean())),row=1,col=j)
    fig.update_layout(title='Massachusetts | Comparing three and five groups<br><sup>Postal-ZIP baseline · hover for ZIP, original measures and uncertainty. Rings mark the same 11 unusual profiles.</sup>',template='plotly_white',height=760,margin=dict(l=65,r=35,t=105,b=190),legend=dict(orientation='h',y=-.22,font=dict(size=10)),hoverlabel=dict(namelength=-1,font_size=12))
    # Keep scales equal; synchronized ranges are avoided because Plotly forbids matches + scaleanchor on the same axis.
    write_html(fig,ext/'01_maps_interactive.html')
    # Heatmap exactly same cases; raw values in cells, standardized colors only.
    z=(d[F]-d[F].mean())/d[F].std(ddof=0); z.index=d.ZIPCODE; zz=z.loc[ORDER]
    fig,ax=plt.subplots(figsize=(15.5,8.4));fig.subplots_adjust(left=.19,right=.94,top=.82,bottom=.23);im=ax.imshow(zz,cmap='RdBu_r',norm=Normalize(-3,3,clip=True),aspect='auto'); ax.set_xticks(range(10),['Broadband\nsubscription','No\ncomputer','Computer,\nno internet','Median\nfamily income','Families\nunder $25k','Families\n$150k+','Math\nattainment','ELA\nattainment','Math\nparticipation','ELA\nparticipation'],fontsize=9);ax.set_yticks(range(len(cases)),[f'{r.ZIPCODE}  {r.Place}' for _,r in cases.iterrows()],fontsize=10)
    ax.tick_params(length=0); ax.set_xticks(np.arange(-.5,10,1),minor=True);ax.set_yticks(np.arange(-.5,len(cases),1),minor=True);ax.grid(which='minor',color='white',linewidth=1.1);ax.tick_params(which='minor',bottom=False,left=False)
    for i,r in cases.iterrows():
        for j,f in enumerate(F):ax.text(j,i,fmt(r[f],j),ha='center',va='center',fontsize=8.6,color='white' if abs(zz.iloc[i,j])>1.7 else '#172b45')
    fig.suptitle('What makes the 11 highlighted areas unusual?',x=.045,ha='left',fontsize=21,fontweight='bold',y=.96);fig.text(.045,.895,'Numbers show actual estimates; colors compare each measure with the average across the 411 areas.',fontsize=11,color='#526174'); cb=fig.colorbar(im,ax=ax,orientation='horizontal',fraction=.055,pad=.15,aspect=35,ticks=[-3,-2,-1,0,1,2,3]);cb.ax.set_xticklabels(['Much lower','−2','−1','Average','+1','+2','Much higher']);cb.set_label('Difference from sample average, measured in standard deviations (color capped at ±3)')
    fig.text(.045,.035,'Red = higher numeric value; blue = lower numeric value. Neither color automatically means better or worse.\nDevens broadband is highly uncertain (±33.74 percentage points); Boston income is at the Census reporting ceiling. School outcomes use postal ZIPs, not student residence; Devens and Boston attainment is geography-sensitive.',fontsize=10);fig.savefig(ext/'03_outlier_feature_heatmap.png',dpi=200,bbox_inches='tight',pad_inches=.2);plt.close(fig)
    # Broadband-only map (point estimates, not availability).
    fig,ax=plt.subplots(figsize=(10.3,6.2));fig.subplots_adjust(top=.83,bottom=.16,left=.1,right=.93);sc=ax.scatter(d.Longitude,d.Latitude,c=d.Broadband_Rate*100,cmap='viridis',vmin=70,vmax=100,s=34,edgecolors='white',linewidths=.25);ax.scatter(flags.Longitude,flags.Latitude,s=110,facecolors='none',edgecolors='#20252c',linewidths=1.25);ax.set(xlim=xl,ylim=yl,xlabel='Longitude',ylabel='Latitude');ax.set_aspect(1/np.cos(np.deg2rad(d.Latitude.mean())));ax.grid(alpha=.2);fig.colorbar(sc,ax=ax,label='Households with broadband subscription (%)',shrink=.85);fig.suptitle('Massachusetts | Household broadband subscription',x=.08,ha='left',fontsize=18,fontweight='bold');fig.text(.08,.035,'2020–2024 ACS five-year estimates · 411 school-linked ZCTAs · rings identify unusual multivariate profiles.\nSubscription is not infrastructure availability. Point locations are representative, not coverage boundaries.',fontsize=9);fig.savefig(ext/'04_broadband_subscription.png',dpi=200,bbox_inches='tight',pad_inches=.2);plt.close(fig)
    table=pd.DataFrame({'ZCTA':cases.ZIPCODE,'Place':cases.Place,'Broadband subscription (%)':(cases.Broadband_Rate*100).round(2),'Broadband MOE (percentage points)':cases.BB_MOE.round(2),'Approx. 90% interval lower (%)':cases.BB_lo.round(2),'Approx. 90% interval upper (%)':cases.BB_hi.round(2),'Median family income ($; 250001 denotes reporting ceiling)':cases.ACS_Median_Family_Income.astype(int),'No computer (%)':(cases.No_Computer_Rate*100).round(2),'Computer without internet (%)':(cases.Computer_No_Internet_Rate*100).round(2),'Families under $25k (%)':(cases.Low_Income_Share_lt25k*100).round(2),'Families $150k or more (%)':(cases.High_Income_Share_150k_plus*100).round(2),'Math attainment (%)':cases[F[6]].round(2),'ELA attainment (%)':cases[F[7]].round(2),'Math participation (%)':cases[F[8]].round(2),'ELA participation (%)':cases[F[9]].round(2),'Three-group profile':[name(3,c) for c in cases.K3_3PC],'Five-group profile':[name(5,c) for c in cases.K5_3PC],'Flagged school points recorded in this ZIP':cases.Postal_flags,'Flagged school points spatially in this ZCTA':cases.Spatial_incoming_flags,'Reason for review':cases.Case_note})
    table.to_csv(ext/'05_outlier_case_summary.csv',index=False)
    pd.DataFrame({'ZCTA':d.ZIPCODE,'Place':d.Place,'Latitude':d.Latitude,'Longitude':d.Longitude,'Broadband subscription (%)':(d.Broadband_Rate*100).round(4),'Broadband MOE (percentage points)':d.BB_MOE.round(4),'Approx. 90% interval lower (%)':d.BB_lo.round(4),'Approx. 90% interval upper (%)':d.BB_hi.round(4),'Three-group profile':[name(3,c) for c in d.K3_3PC],'Five-group profile':[name(5,c) for c in d.K5_3PC],'Unusual overall profile':d.Flag}).to_csv(ext/'06_broadband_comparison_data_411.csv',index=False)
    d[['ZIPCODE','Place','Flag','Postal_flags','Spatial_incoming_flags','BB_MOE','BB_lo','BB_hi']+F+P+[f'{a}{k}' for k in [3,5,10] for a in ['N','D','R']]+[f'K{k}_3PC' for k in [3,5,10]]].to_csv(tech/'all_zip_3d_diagnostics.csv',index=False)
    # 3D: identical PCA positions, fixed axis ranges/camera, loading arrows scaled for display.
    def setup3(fig,title):
        fig.update_layout(title=title,template='plotly_white',height=830,margin=dict(l=10,r=15,t=90,b=30),scene=dict(xaxis=dict(title=AX[0],range=[d[P[0]].min()-1,d[P[0]].max()+1]),yaxis=dict(title=AX[1],range=[d[P[1]].min()-1,d[P[1]].max()+1]),zaxis=dict(title=AX[2],range=[d[P[2]].min()-1,d[P[2]].max()+1]),aspectmode='data',camera=dict(eye=dict(x=1.55,y=1.5,z=1.1))),legend=dict(font=dict(size=10)),hoverlabel=dict(font_size=11))
    def add_arrows(fig):
        for i,(f,row) in enumerate(loads.iterrows()):
            v=row.to_numpy()*5;txt=f'{L[i]}<br>Component coefficients: '+', '.join(f'{a:+.3f}' for a in row)
            fig.add_trace(go.Scatter3d(x=[0,v[0]],y=[0,v[1]],z=[0,v[2]],mode='lines',line=dict(color='#424b59',width=4),name=L[i],showlegend=False,text=[txt,txt],hovertemplate='%{text}<extra></extra>'))
            fig.add_trace(go.Cone(x=[v[0]],y=[v[1]],z=[v[2]],u=[v[0]*.17],v=[v[1]*.17],w=[v[2]*.17],anchor='tip',sizemode='absolute',sizeref=.25,colorscale=[[0,'#424b59'],[1,'#424b59']],showscale=False,hoverinfo='skip',showlegend=False))
    def rings(fig,k=None):
        fig.add_trace(go.Scatter3d(x=flags[P[0]],y=flags[P[1]],z=flags[P[2]],mode='markers',marker=dict(size=8,symbol='circle-open',color='#111827',line=dict(width=3)),name='Global outliers (11)',text=[hover(r,k,True) for _,r in flags.iterrows()],hovertemplate='%{text}<extra></extra>'))
    palette=['#276b9b','#e1ad49','#55a4a4','#b95040','#8059a0','#253858','#bb6c26','#4a8752','#be7995','#171717']
    for k in [3,5,10]:
        fig=go.Figure()
        for c,g in d.groupby(f'K{k}_3PC'):
            fig.add_trace(go.Scatter3d(x=g[P[0]],y=g[P[1]],z=g[P[2]],mode='markers',marker=dict(size=4,color=COLORS.get(k,{}).get(c,palette[int(c)]),opacity=.78),name=f'{name(k,c)} ({len(g)})',text=[hover(r,k,True) for _,r in g.iterrows()],hovertemplate='%{text}<extra></extra>'))
        rings(fig,k);add_arrows(fig);setup3(fig,f'Participation-retained PCA | {k} groups<br><sup>10 original measures; 80.1% of variation in three components. Arrows: component coefficients, scaled 5× for display; hover for labels.</sup>');write_html(fig,tech/f'3d_{k}_groups_outliers.html')
    for col,title,scale,colors in [('PCA_KDE_OutlierPercentile','Global outlier percentile','Outlier percentile','Viridis'),('BB_MOE','Broadband estimate uncertainty','MOE (percentage points)','Plasma'),('Postal_flags','Geographic review flags','Flagged recorded school IDs','Oranges')]:
        fig=go.Figure();v=d[col]*100 if col=='PCA_KDE_OutlierPercentile' else d[col];fig.add_trace(go.Scatter3d(x=d[P[0]],y=d[P[1]],z=d[P[2]],mode='markers',marker=dict(size=5,color=v,colorscale=colors,showscale=True,colorbar=dict(title=scale),opacity=.8),name=title,text=[hover(r,None,True) for _,r in d.iterrows()],hovertemplate='%{text}<extra></extra>'));rings(fig);setup3(fig,title+' | Same three-dimensional PCA positions<br><sup>Diagnostic overlay only; no uncertainty-adjusted PCA or geographic reaggregation.</sup>');write_html(fig,tech/f'3d_{col.lower()}.html')
    # Additional small comparison figure for internal use or optional external sharing.
    subset=d.set_index('ZIPCODE').loc[['01432','01434','01464','01105','01840','01022']].reset_index();fig,ax=plt.subplots(figsize=(10,5)); y=np.arange(len(subset));v=subset.Broadband_Rate*100;ax.errorbar(v,y,xerr=[v-subset.BB_lo,subset.BB_hi-v],fmt='o',color='#276b9b',ecolor='#65788c',capsize=4);ax.set_yticks(y,[f'{r.Place} ({r.ZIPCODE})' for _,r in subset.iterrows()]);ax.invert_yaxis();ax.set(xlim=(30,102),xlabel='Households with broadband subscription (%)',title='Selected areas | Broadband estimates and approximate 90% intervals');ax.grid(axis='x',alpha=.3);fig.tight_layout();fig.savefig(tech/'broadband_uncertainty_comparison.png',dpi=190);plt.close(fig)
    print(f'PASS: 411 ZIPs, 11 consistent outlier flags; 45 school geography flags. Outputs: {out.resolve()}')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--output',type=Path,default=None);a=p.parse_args();run(a.root,a.output or a.root/'final_results_2024/dec8_mbi_presentation')
