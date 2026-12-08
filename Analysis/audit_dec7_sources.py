#!/usr/bin/env python3
"""Read-only validation. Run from Analysis; never changes canonical CSVs.
External data failures are recorded as NOT_RUN, never interpreted as passes.
"""
from pathlib import Path
import argparse, os, json, re, math, hashlib
import numpy as np
import pandas as pd

P=argparse.ArgumentParser(description=__doc__)
P.add_argument('--root',type=Path,default=Path('.'))
P.add_argument('--output',type=Path,default=Path('final_results_2024/data_validation_audit'))
P.add_argument('--filtered-mcas',type=Path)
P.add_argument('--schools',type=Path)
P.add_argument('--corrections',type=Path)
P.add_argument('--primary',type=Path)
P.add_argument('--master',type=Path)
P.add_argument('--state-file',type=Path,help='Optional local 2024 TIGER state shapefile or ZIP')
P.add_argument('--zcta-file',type=Path,help='Optional local 2024 TIGER ZCTA shapefile or ZIP')
P.add_argument('--historical-directory',type=Path,help='Independently sourced 2023-24 CSV: SCHID,ADDRESS,ZIPCODE,Source_URL; one row per campus')
P.add_argument('--skip-boundaries',action='store_true')
P.add_argument('--skip-acs',action='store_true')
P.add_argument('--source-only',action='store_true',help='Only audit original filtered MCAS and school source')
a=P.parse_args(); r=a.root.resolve(); o=a.output.resolve(); o.mkdir(parents=True,exist_ok=True)
status=[]
def record(task,state,detail):
    status.append(dict(check=task,status=state,detail=str(detail)))
    print(f'[{state}] {task}: {detail}',flush=True)
def save(x,name): x.to_csv(o/name,index=False)
def read(p): return pd.read_csv(p,dtype=str,low_memory=False)
def ids(s,n): return s.astype('string').str.strip().str.replace(r'\.0$','',regex=True).str.fullmatch(r'\d{1,'+str(n)+'}').where(lambda x:x,False)
def norm(s,n):
    v=s.astype('string').str.strip().str.replace(r'\.0$','',regex=True)
    return v.where(v.str.fullmatch(r'\d{1,'+str(n)+'}').fillna(False)).str.zfill(n)
def normaddr(s): return re.sub(r'[^A-Z0-9]','',str(s).upper())
def find_filtered():
    candidates=[r/'mcas_zip_outputs_2024_corrected_test/mcas_filtered_before_zip_merge.csv',Path.home()/'Desktop/digital_divide_archive_2026-11-29/test_outputs/mcas_zip_outputs_2024_corrected_test/mcas_filtered_before_zip_merge.csv',r/'mcas_filtered_before_zip_merge.csv']
    candidates += sorted(r.glob('mcas_zip_outputs*/mcas_filtered_before_zip_merge.csv'))
    for p in candidates:
        if p.is_file(): return p
    raise FileNotFoundError('Use --filtered-mcas with the validated mcas_filtered_before_zip_merge.csv')

def source_audit():
    import geopandas as gpd
    mp=a.filtered_mcas or find_filtered(); sp=a.schools or r/'Schools/SCHOOLS_PT.shp'
    m=read(mp); s=gpd.read_file(sp).to_crs(4326)
    m['ORG_CODE']=norm(m['ORG_CODE'],8); s['SCHID']=norm(s['SCHID'],8); s['ZIPCODE']=norm(s['ZIPCODE'],5)
    if m.ORG_CODE.isna().any(): raise ValueError('Invalid MCAS organization code')
    if not (len(m)==9805 and m.ORG_CODE.nunique()==1346 and m.SY.astype(str).eq('2024').all()): raise ValueError('Filtered source does not match expected 2024 audited data')
    record('filtered source','PASS',f'{len(m)} rows; {m.ORG_CODE.nunique()} IDs; {mp}')
    s['Original_ZIPCODE']=s.ZIPCODE
    cp=a.corrections or r/'school_zip_manual_corrections.csv'
    if cp.exists():
        c=read(cp); c['SCHID']=norm(c.SCHID,8); c['Original_ZIPCODE']=norm(c.Original_ZIPCODE,5); c['Corrected_ZIPCODE']=norm(c.Corrected_ZIPCODE,5)
        for row in c.itertuples(index=False):
            mask=s.SCHID.eq(row.SCHID)&s.ZIPCODE.eq(row.Original_ZIPCODE)
            if not mask.any(): raise ValueError(f'Correction did not match source: {row.SCHID}')
            s.loc[mask,'ZIPCODE']=row.Corrected_ZIPCODE
        record('explicit ZIP corrections','PASS',str(cp))
    else: record('explicit ZIP corrections','NOT_RUN','Correction CSV unavailable; no changes applied')
    s['Longitude']=s.geometry.x;s['Latitude']=s.geometry.y
    cols=['SCHID','NAME','ADDRESS','TOWN','ZIPCODE','Original_ZIPCODE','GRADES','TYPE_DESC','DIST_NAME','Longitude','Latitude']
    srel=s[s.SCHID.isin(m.ORG_CODE)].copy(); counts=srel.groupby('SCHID').ZIPCODE.nunique(); school_ids=set(srel.SCHID.dropna());
    rows=[]
    for code,g in m.groupby('ORG_CODE'):
        h=srel[srel.SCHID==code]; n=counts.get(code,0)
        state='SAFE_ONE_ZIP' if n==1 else 'MULTIPLE_ZIPS' if n>1 else 'ABSENT_FROM_MASSGIS' if code not in school_ids else 'NO_VALID_ZIP'
        row=dict(ORG_CODE=code,ORG_NAME=' | '.join(sorted(g.ORG_NAME.dropna().unique())),DIST_NAME=' | '.join(sorted(g.DIST_NAME.dropna().unique())),ORG_TYPE=' | '.join(sorted(g.ORG_TYPE.dropna().unique())),MCAS_rows=len(g),Subjects=' | '.join(sorted(g.SUBJECT.dropna().unique())),Grades=' | '.join(sorted(g.TEST_GRADE.dropna().unique())),MassGIS_records=len(h),Distinct_ZIPs=n,MassGIS_ZIPs=' | '.join(sorted(h.ZIPCODE.dropna().unique())),Match_status=state,Historical_address_status='UNVERIFIED',DESE_lookup=f'https://profiles.doe.mass.edu/profiles/general.aspx?orgcode={code}&orgtypecode=6')
        rows.append(row)
    allids=pd.DataFrame(rows); exclusions=allids[allids.Match_status!='SAFE_ONE_ZIP'].copy();
    exclusions['Investigation_status']=np.where(exclusions.Match_status.eq('MULTIPLE_ZIPS'),'Multiple campus records documented; campus-specific 2024 outcomes needed','Not in supplied school layer; historical reason not established')
    save(allids,'01_all_school_id_audit.csv');save(exclusions,'02_excluded_school_ids.csv'); save(srel[srel.SCHID.isin(exclusions.ORG_CODE)][cols].drop(columns='geometry',errors='ignore'),'03_ambiguous_campus_records.csv')
    ex=m[m.ORG_CODE.isin(exclusions.ORG_CODE)].merge(exclusions[['ORG_CODE','Match_status']],on='ORG_CODE',validate='many_to_one');save(ex,'04_excluded_mcas_rows.csv');save(ex.groupby(['Match_status','SUBJECT','TEST_GRADE']).size().rename('rows').reset_index(),'05_exclusion_subject_grade_impact.csv');save(ex.groupby(['Match_status','DIST_NAME']).size().rename('rows').reset_index(),'06_exclusion_district_impact.csv');save(srel[cols],'07_matched_school_source_addresses.csv')
    n=allids.Match_status.value_counts().to_dict(); record('school ZIP crosswalk counts','PASS' if n=={'SAFE_ONE_ZIP':1309,'ABSENT_FROM_MASSGIS':34,'MULTIPLE_ZIPS':3} and len(ex)==254 else 'REVIEW',f'{n}; {len(ex)} excluded MCAS rows')
    if a.historical_directory:
        h=read(a.historical_directory); required={'SCHID','ADDRESS','ZIPCODE','Source_URL'}
        if not required.issubset(h): raise ValueError('Historical directory requires SCHID, ADDRESS, ZIPCODE, Source_URL')
        h['SCHID']=norm(h.SCHID,8);h['ZIPCODE']=norm(h.ZIPCODE,5)
        result=[]
        for row in srel[cols].itertuples(index=False):
            candidates=h[h.SCHID.eq(row.SCHID)]; match=candidates[candidates.ZIPCODE.eq(row.ZIPCODE)&candidates.ADDRESS.map(normaddr).eq(normaddr(row.ADDRESS))&candidates.Source_URL.fillna('').str.startswith(('https://','http://'))]
            result.append(dict(SCHID=row.SCHID,MassGIS_address=row.ADDRESS,MassGIS_ZIP=row.ZIPCODE,Historical_records=len(candidates),Historical_ZIPs=' | '.join(sorted(candidates.ZIPCODE.dropna().unique())),Historical_addresses=' | '.join(candidates.ADDRESS.dropna().unique()),Historical_sources=' | '.join(candidates.Source_URL.dropna().unique()),Status='EXACT_NORMALIZED_MATCH' if len(match) else 'REVIEW' if len(candidates) else 'NO_HISTORICAL_RECORD'))
        save(pd.DataFrame(result),'08_independent_address_comparison.csv');save(h[h.SCHID.isin(exclusions.ORG_CODE)],'08b_excluded_ids_historical_candidates.csv');record('independent historical address comparison','REVIEW','Exact normalized matches and discrepancies written; verify directory vintage and nonmatches manually')
    else: record('independent historical address verification','NOT_RUN','Supply independently sourced 2023–24 directory via --historical-directory; no historical address is assumed verified')
    return srel[srel.SCHID.isin(allids.loc[allids.Match_status.eq('SAFE_ONE_ZIP'),'ORG_CODE'])].copy()

def get_primary():
    p=read(a.primary or r/'final_results_2024/data_corrected/primary_analysis_C_math_ela_attainment_corrected_411.csv');p.ZIPCODE=norm(p.ZIPCODE,5)
    if len(p)!=411 or not p.ZIPCODE.is_unique or p.ZIPCODE.isna().any(): raise ValueError('Primary must contain 411 unique valid ZIPs')
    return p

def download(url,path):
    import requests
    if path.exists() and path.stat().st_size>0:return path
    tmp=path.with_suffix(path.suffix+'.part')
    print('Downloading',url,flush=True)
    with requests.get(url,stream=True,timeout=(30,180)) as response:
        response.raise_for_status()
        with tmp.open('wb') as f:
            for chunk in response.iter_content(1024*1024): f.write(chunk)
    tmp.replace(path);return path

def geography(s):
    import geopandas as gpd
    p=get_primary(); cache=o/'source_cache';cache.mkdir(exist_ok=True)
    state=a.state_file or download('https://www2.census.gov/geo/tiger/TIGER2024/STATE/tl_2024_us_state.zip',cache/'tl_2024_us_state.zip')
    zfile=a.zcta_file or download('https://www2.census.gov/geo/tiger/TIGER2024/ZCTA520/tl_2024_us_zcta520.zip',cache/'tl_2024_us_zcta520.zip')
    st=gpd.read_file(state).to_crs(4326); ma=st[st.STATEFP.astype(str).eq('25')].geometry.unary_union
    z=gpd.read_file(zfile,bbox=ma.bounds).to_crs(4326); key=next(k for k in ['ZCTA5CE20','GEOID20'] if k in z);z['Polygon_ZCTA']=norm(z[key],5)
    if not z.Polygon_ZCTA.is_unique: raise ValueError('Duplicate ZCTA polygon keys')
    lookup=z.set_index('Polygon_ZCTA').geometry
    def points(df,zipcol):
        points=gpd.GeoDataFrame(df.copy(),geometry=gpd.points_from_xy(pd.to_numeric(df.Longitude),pd.to_numeric(df.Latitude)),crs=4326); points['Point_in_MA']=points.geometry.map(lambda g: bool(ma.covers(g)) if not g.is_empty else False)
        points['Assigned_ZCTA_polygon_found']=points[zipcol].isin(lookup.index)
        points['Point_in_assigned_ZCTA']=[bool(lookup.loc[k].covers(g)) if k in lookup.index and not g.is_empty else pd.NA for k,g in zip(points[zipcol],points.geometry)]
        return points
    pg=points(p[['ZIPCODE','Latitude','Longitude']],'ZIPCODE'); save(pd.DataFrame(pg.drop(columns='geometry')),'09_analysis_point_polygon_audit.csv')
    record('analysis representative points inside MA','PASS' if pg.Point_in_MA.all() else 'REVIEW',f'{pg.Point_in_MA.sum()}/{len(pg)} inside')
    record('analysis points inside same-code ZCTA','PASS' if pg.Point_in_assigned_ZCTA.fillna(False).all() else 'REVIEW',f'{pg.Point_in_assigned_ZCTA.fillna(False).sum()}/{len(pg)} inside')
    # Check all master ZIP polygons intersect MA (master does not contain point coordinates).
    master=read(a.master or r/'final_results_2024/data_corrected/master_acs_mcas_2024_corrected_412.csv');master.ZIPCODE=norm(master.ZIPCODE,5)
    master_geo=pd.DataFrame({'ZIPCODE':master.ZIPCODE,'Polygon_found':master.ZIPCODE.isin(lookup.index),'Polygon_intersects_MA':[bool(lookup.loc[k].intersects(ma)) if k in lookup.index else False for k in master.ZIPCODE]});save(master_geo,'09b_master_zcta_state_intersection.csv');record('master ZCTA polygons intersect MA','PASS' if master_geo.Polygon_intersects_MA.all() else 'REVIEW',f'{master_geo.Polygon_intersects_MA.sum()}/{len(master_geo)}')
    if s is not None:
        sg=points(pd.DataFrame(s.drop(columns='geometry')),'ZIPCODE'); joined=gpd.sjoin(sg[['SCHID','geometry']],z[['Polygon_ZCTA','geometry']],how='left',predicate='intersects'); actual=joined.groupby(level=0).Polygon_ZCTA.agg(lambda x:' | '.join(sorted(set(x.dropna())))); sg['Actual_intersecting_ZCTA']=actual.reindex(sg.index); save(pd.DataFrame(sg.drop(columns='geometry')),'10_school_point_polygon_audit.csv');record('school points inside MA','PASS' if sg.Point_in_MA.all() else 'REVIEW',f'{sg.Point_in_MA.sum()}/{len(sg)} campus records'); record('school points inside assigned ZCTA','PASS' if sg.Point_in_assigned_ZCTA.fillna(False).all() else 'REVIEW',f'{sg.Point_in_assigned_ZCTA.fillna(False).sum()}/{len(sg)}; mismatch is a flag, not automatic ZIP correction')

def acs():
    import requests
    p=get_primary(); keys=['B28003_001','B28003_004','B28003_005','B28003_006','B19101_001','B19101_002','B19101_003','B19101_004','B19101_005','B19101_016','B19101_017','B19113_001']; variables=[k+s for k in keys for s in ['E','M']]
    params={'get':'NAME,'+','.join(variables),'for':'zip code tabulation area:*'}
    if os.environ.get('CENSUS_API_KEY'):params['key']=os.environ['CENSUS_API_KEY']
    response=requests.get('https://api.census.gov/data/2024/acs/acs5',params=params,timeout=(20,120));
    if not response.ok: raise RuntimeError(f'Census API HTTP {response.status_code}; check API key/network (key not printed)')
    try: data=response.json()
    except ValueError: raise RuntimeError('Census API did not return JSON; check access/API key') from None
    x=pd.DataFrame(data[1:],columns=data[0]).rename(columns={'zip code tabulation area':'ZIPCODE'});x=x[x.ZIPCODE.isin(p.ZIPCODE)].copy()
    for col in variables: x[col]=pd.to_numeric(x[col],errors='coerce').where(lambda v:v>=0)
    if not x.ZIPCODE.is_unique or len(x)!=len(p): raise ValueError(f'ACS returned {len(x)} of {len(p)} expected ZCTAs')
    save(x,'11_acs_2024_estimates_and_moe.csv'); x=x.set_index('ZIPCODE'); p=p.set_index('ZIPCODE');rows=[]
    specs=[('Broadband_Rate',['B28003_004'],'B28003_001'),('No_Computer_Rate',['B28003_006'],'B28003_001'),('Computer_No_Internet_Rate',['B28003_005'],'B28003_001'),('Low_Income_Share_lt25k',[f'B19101_{i:03}' for i in range(2,6)],'B19101_001'),('High_Income_Share_150k_plus',['B19101_016','B19101_017'],'B19101_001')]
    for zip,row in x.iterrows():
        for feature,nums,den in specs:
            N=sum(row[k+'E'] for k in nums); D=row[den+'E']; mn=math.sqrt(sum(row[k+'M']**2 for k in nums));md=row[den+'M']; est=N/D if D>0 else np.nan
            # Census subset proportion approximation; general ratio formula when radicand <0.
            q=mn**2-est**2*md**2; moe=math.sqrt(q if q>=0 else mn**2+est**2*md**2)/D if D>0 and np.isfinite(q) else np.nan
            rows.append(dict(ZIPCODE=zip,Feature=feature,Committed_estimate=float(p.loc[zip,feature]),API_estimate=est,MOE90=moe,CI90_lower=max(0,est-moe) if np.isfinite(moe) else np.nan,CI90_upper=min(1,est+moe) if np.isfinite(moe) else np.nan,Method='subset proportion approximation' if q>=0 else 'ratio fallback',Estimate_agrees=np.isclose(est,float(p.loc[zip,feature]),rtol=1e-9,atol=1e-9)))
        feature='ACS_Median_Family_Income';est=row.B19113_001E;moe=row.B19113_001M; censored=est>=250001
        rows.append(dict(ZIPCODE=zip,Feature=feature,Committed_estimate=float(p.loc[zip,feature]),API_estimate=est,MOE90=moe,CI90_lower=max(0,est-moe) if np.isfinite(moe) and not censored else np.nan,CI90_upper=est+moe if np.isfinite(moe) and not censored else np.nan,Method='income ceiling: interval not interpreted' if censored else 'published median MOE',Estimate_agrees=np.isclose(est,float(p.loc[zip,feature]))))
    df=pd.DataFrame(rows);save(df,'12_acs_feature_uncertainty.csv');save(df[df.ZIPCODE.isin(['01434','01432','01464','01105','01022','01840','02032','02673','01301','01370','02116'])],'13_case_study_uncertainty.csv');record('ACS estimates vs committed data','PASS' if df.Estimate_agrees.all() else 'REVIEW',f'{df.Estimate_agrees.sum()}/{len(df)} agree');record('ACS MOE availability','PASS' if df.MOE90.notna().all() else 'REVIEW',f'{df.MOE90.notna().sum()}/{len(df)} available; approximate ratio intervals, no PCA refit')

s=None
try: s=source_audit()
except Exception as e: record('school source audit','FAILED',f'{type(e).__name__}: {e}')
if not a.source_only:
    if a.skip_boundaries: record('geographic polygon checks','NOT_RUN','Skipped by command line')
    else:
        try: geography(s)
        except Exception as e: record('geographic polygon checks','NOT_RUN',f'{type(e).__name__}: {e}')
    if a.skip_acs: record('ACS MOE retrieval','NOT_RUN','Skipped by command line')
    else:
        try: acs()
        except Exception as e: record('ACS MOE retrieval','NOT_RUN',f'{type(e).__name__} (network/API/input issue; details suppressed to avoid leaking key)')
else: record('geography and ACS','NOT_RUN','Source-only audit')
save(pd.DataFrame(status),'00_validation_status.csv')
print('Audit output:',o)
