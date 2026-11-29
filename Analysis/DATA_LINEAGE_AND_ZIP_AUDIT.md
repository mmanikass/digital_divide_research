# Massachusetts Digital Divide Project
## Data Lineage, ZIP/ZCTA Audit, and Reproducibility Notes

### Purpose

This document records the validated data lineage for the Massachusetts Digital Divide project, with particular attention to school-to-ZIP assignment, ZIP-to-ZCTA matching, data exclusions, and known data-quality issues.

The goal is to make the analysis reproducible and to distinguish:

1. source data as originally supplied,
2. explicit data corrections,
3. observations excluded because they could not be safely assigned to one ZIP,
4. ZIP/ZCTA merge assumptions, and
5. the final complete-case dataset used for PCA and clustering.

The project currently uses 2024 MCAS school-level results combined with 2024 ACS 5-year ZCTA estimates and Census ZCTA representative-point geography.

---

# 1. Overall data lineage

The validated pipeline is:

```text
Raw 2024 MCAS achievement file
        |
        v
Filter to:
- 2024
- All Students
- Math + ELA grades 3-8
- Science grades 5 and 8
        |
        v
9,805 filtered MCAS rows
1,346 unique MCAS organization codes
        |
        v
Match MCAS school organization codes to MassGIS SCHOOLS_PT
        |
        +--> 1,312 MCAS organization codes found somewhere in MassGIS
        |
        +--> 1,309 safe one-ZIP school IDs
        |
        +--> 34 MCAS school IDs not found in MassGIS
        |
        +--> 3 relevant MCAS school IDs associated with multiple MassGIS ZIPs
        |
        v
Exclude school IDs that cannot be safely assigned to exactly one ZIP
        |
        v
Apply documented manual school-ZIP correction:
04940205 Pioneer Charter School of Science
01249 -> 02149
        |
        v
Aggregate MCAS outcomes by physical school-location ZIP
        |
        v
412 unique school-location ZIP observations
        |
        v
Merge with cached 2024 ACS 5-year ZCTA features
        |
        v
412 / 412 matched
0 unmatched ZIP/ZCTAs
        |
        v
Merge Census 2024 ZCTA Gazetteer coordinates
        |
        v
412 / 412 matched
0 missing latitude/longitude
        |
        v
Merged master dataset
412 unique ZIP/ZCTA rows
        |
        v
Complete-case filter for primary analysis variables
        |
        +--> 1 ZIP excluded: 02111
             missing ACS_Median_Family_Income
        |
        v
Primary PCA / clustering dataset
411 unique ZIP/ZCTA observations
```

The corrected MCAS stage contains 412 rows, 412 unique ZIPs, zero duplicates, no `01249`, and a valid `02149` observation.

---

# 2. Raw MCAS source and filtering

The primary raw MCAS file is:

```text
Analysis/MCAS_Achievement_Results_20260927.csv
```

Several copies of this raw file existed during development. SHA-256 comparison showed that the copies were byte-identical, so the canonical file above is used for reproducibility.

The 2024 MCAS filtering logic retains:

- year = 2024,
- student group = `All Students`,
- Mathematics grades 03-08,
- English Language Arts grades 03-08,
- Science grades 05 and 08.

The validated filtered dataset contains:

- **9,805 MCAS rows**
- **1,346 unique organization codes**
- ELA: **4,236 rows**
- Mathematics: **4,235 rows**
- Science: **1,334 rows**

The corrected MCAS builder reports those same counts before the school-location merge.

---

# 3. School-location ZIP assignment

MCAS results do not directly provide the geographic unit used in the final analysis. School organization codes are matched to the MassGIS `SCHOOLS_PT` shapefile to obtain school-location ZIP codes.

The relevant source is:

```text
Analysis/Schools/SCHOOLS_PT.shp
```

The matching audit produced:

- filtered MCAS organization codes: **1,346**
- unique MassGIS school IDs: **2,438**
- MassGIS IDs safe for one-ZIP matching: **2,434**
- MCAS IDs found anywhere in MassGIS: **1,312**
- MCAS IDs safe for one-ZIP matching: **1,309**
- MCAS IDs not found in MassGIS: **34**
- relevant MCAS IDs with multiple MassGIS ZIPs: **3**
- any-MassGIS match rate: **97.47%**
- safe one-ZIP match rate: **97.25%**

The corrected MCAS run reproduces these counts.

## Important interpretation

The geographic unit in the analysis is therefore:

> **physical school-location ZIP**

It is **not** student home ZIP and should not be interpreted as student residential geography.

This is an ecological aggregation. A school may enroll students from several municipalities or ZIP codes, particularly charter schools, regional schools, private-placement arrangements, or schools serving specialized populations.

---

# 4. MCAS rows excluded during the school-to-ZIP merge

The one-ZIP merge does not include every filtered MCAS school row.

Two categories of organization codes are excluded:

1. **34 organization codes not found in MassGIS**
2. **3 organization codes found in MassGIS but associated with multiple ZIP codes**

Together, these represent **37 school organization codes** that cannot be safely assigned to exactly one school-location ZIP without additional external evidence.

The affected rows are:

- 34 unmatched MassGIS school IDs: **223 filtered MCAS rows**
- 3 relevant multi-ZIP school IDs: **31 filtered MCAS rows**
- total excluded from the one-ZIP merge: **254 filtered MCAS rows**

Therefore:

```text
254 / 9,805 = 2.5905%
```

Approximately **2.59% of the filtered MCAS rows are excluded at the school-to-ZIP assignment stage**.

This is an important methodological distinction. Reporting only the 34 unmatched IDs and 223 rows would understate the total one-ZIP merge exclusion because it would omit the 3 multi-ZIP IDs and their 31 rows.

The 3 relevant multi-ZIP school organization codes are:

```text
04280305
04840505
04990305
```

A fourth MassGIS school ID, `04520505`, is associated with multiple MassGIS ZIPs but has no rows in the filtered MCAS subset, so it does not affect this analysis.

No multi-ZIP school is manually assigned to one ZIP without authoritative evidence.

---

# 5. Pioneer Charter School of Science ZIP correction

A specific source-data inconsistency was identified for:

```text
SCHID: 04940205
School: Pioneer Charter School of Science
```

The school-level source records the address as:

```text
51-59 Summer Street
Everett, MA 01249
```

The city/address and ZIP are internally inconsistent. The current Massachusetts DESE school profile still displays the Everett street address with ZIP `01249`.

However, the official Massachusetts DESE district profile for Pioneer Charter School of Science lists:

```text
51-59 Summer Street
Everett, MA 02149
```


Older DESE district records also consistently show the same Everett address with ZIP `02149`, while historical school-level records reproduce the `01249` inconsistency.

This supports treating `01249` as a school-level source-data ZIP error rather than a valid geographic assignment.

## Explicit correction

The correction is stored in:

```text
Analysis/school_zip_manual_corrections.csv
```

with:

```text
SCHID: 04940205
Original_ZIPCODE: 01249
Corrected_ZIPCODE: 02149
```

The correction is applied explicitly and reproducibly by:

```text
Analysis/build_mcas_zip_dataset_v5.py
```

It is not silently hardcoded into the aggregated dataset.

The corrected MCAS run confirms:

- all 14 filtered Pioneer MCAS rows are assigned to `02149`,
- `01249` no longer appears,
- `02149` is present,
- the aggregated MCAS dataset contains 412 unique ZIPs with zero duplicates.

This correction reduces the aggregate ZIP count from the prior 413-row version to 412 because Pioneer is merged into the already existing `02149` aggregate rather than forming a spurious separate `01249` observation.

---

# 6. MCAS ZIP aggregation

After safe school-to-ZIP matching and the Pioneer correction, school-level MCAS observations are aggregated by physical school-location ZIP.

The corrected output contains:

```text
412 rows
412 unique ZIPs
0 duplicate ZIPs
```

`01249` is absent and `02149` is present.

The primary corrected MCAS output is generated from:

```text
Analysis/build_mcas_zip_dataset_v5.py
```

The corrected build was validated in a temporary test-output directory before the canonical corrected datasets were preserved under `Analysis/final_results_2024/data_corrected/`.

The temporary validation directory is archived outside the repository and is not required to reproduce the final analysis.

---

# 7. ACS merge

The socioeconomic and digital-access variables come from the **2024 American Community Survey 5-year estimates** at Census ZCTA level.

The relevant builder is:

```text
Analysis/build_acs_2024_zcta_v3.py
```

The project uses ACS tables including:

```text
B28002
B28003
B19101
B19113
```

These support measures such as:

- broadband subscription,
- computer access,
- computer without internet,
- household/family income,
- low-income share,
- high-income share,
- median family income.

Negative Census special-value codes are converted to missing values rather than interpreted numerically.

## Cached ACS source used for the corrected audit

For the corrected pipeline audit, the previously downloaded all-ZCTA ACS extract was reused:

```text
Analysis/acs_2024_outputs_expanded/acs_2024_all_zcta_expanded.csv
```

This intentionally holds the ACS source constant so that the audit isolates the impact of the corrected MCAS ZIP assignment rather than introducing differences from a fresh API download.

The cached ACS file contains:

```text
33,772 ZCTAs
```

The corrected MCAS-to-ACS match produced:

```text
MCAS ZIP count: 412
Matched to ACS ZCTA: 412
Unmatched: 0
Match rate: 100%
Merged rows: 412
```

The corrected ACS audit therefore shows a complete **412 / 412** match.

---

# 8. ZIP versus ZCTA caveat

The MCAS geography is represented using school-location **ZIP codes**, while ACS statistics are reported using Census **ZIP Code Tabulation Areas (ZCTAs)**.

A USPS ZIP code and a Census ZCTA are not conceptually identical.

ZIP codes are primarily postal-routing constructs. ZCTAs are Census geographic approximations designed to represent areas associated with ZIP codes.

The analysis therefore uses a practical ZIP-to-ZCTA correspondence based on the shared five-digit code.

This approximation should be stated explicitly in interpretation and reporting.

---

# 9. Census geography merge

Geographic coordinates are obtained using the 2024 Census ZCTA Gazetteer.

The builder is:

```text
Analysis/build_zcta_geography_2024.py
```

The coordinates are **ZCTA representative points**.

They are not:

- school-building coordinates,
- population-weighted centroids,
- student home locations.

The corrected geography merge produced:

```text
Gazetteer ZCTAs: 33,791
Analysis ZIP/ZCTAs: 412
Matched coordinates: 412
Unmatched coordinates: 0
```

The final geography validation confirmed:

```text
rows: 412
unique ZIPs: 412
duplicate ZIPs: 0
missing latitude: 0
missing longitude: 0
01249 present: False
02149 present: True
```



---

# 10. Corrected merged master dataset

The preserved corrected master dataset is:

```text
Analysis/final_results_2024/data_corrected/
master_acs_mcas_2024_corrected_412.csv
```

It contains:

```text
412 rows
412 unique ZIP/ZCTAs
0 duplicate ZIP rows
```

The corrected master contains `02149` and does not contain `01249`.

The old 413-row master should therefore be treated as a previous pipeline version rather than the canonical corrected version.

---

# 11. Primary complete-case analysis dataset

The primary analysis specification is the `C_math_ela_attainment` model.

Its core non-participation features are:

### Digital access

```text
Broadband_Rate
No_Computer_Rate
Computer_No_Internet_Rate
```

### Socioeconomic status

```text
ACS_Median_Family_Income
Low_Income_Share_lt25k
High_Income_Share_150k_plus
```

### Educational attainment

```text
MCAS_Math_M_PLUS_E_PCT_ZIP
MCAS_ELA_M_PLUS_E_PCT_ZIP
```

Participation variables are retained in the later participation-extended PCA model:

```text
MCAS_Math_STU_PART_PCT_WT
MCAS_ELA_STU_PART_PCT_WT
```

The corrected master contains 412 ZIP/ZCTAs, but the primary complete-case analysis contains 411.

Exactly one observation is excluded:

```text
ZIP/ZCTA: 02111
Missing variable: ACS_Median_Family_Income
```

No other primary feature is missing for that observation.

The corrected validation therefore gives:

```text
Master: 412
Primary complete cases: 411
Excluded: 1
```

with `02111` excluded because median family income is unavailable.

The preserved corrected primary file is:

```text
Analysis/final_results_2024/data_corrected/
primary_analysis_C_math_ela_attainment_corrected_411.csv
```

---

# 12. Effect of the Pioneer correction on the modeling results

The Pioneer correction changes the merged master geography but has essentially no effect on the existing primary PCA/clustering results.

This is because the erroneous `01249` observation did not have usable ACS values and had already been removed from the previous complete-case analysis.

After correction:

```text
master dataset: 412 rows
primary complete-case dataset: 411 rows
```

The primary `C_math_ela_attainment` statewide model still reports approximately:

```text
n = 411
k = 2
silhouette ≈ 0.356
PC1 explained variance ≈ 66.6%
PC1 + PC2 explained variance ≈ 80.9%
```

The corrected statewide run reproduces those values.

Therefore, the correction materially improves geographic/data lineage accuracy without materially changing the substantive PCA result.

---

# 13. Broadband variable interpretation

`Broadband_Rate` should be described as:

> **ACS household broadband subscription/adoption rate**

It should **not** be described as broadband infrastructure availability or coverage.

The ACS measures whether households report broadband subscriptions/access characteristics.

True infrastructure availability or service coverage would require a separate source such as:

- FCC Broadband Data Collection / National Broadband Map,
- Massachusetts Broadband Institute,
- or another infrastructure-specific dataset.

All maps and findings should preserve this distinction.

---

# 14. Town / place-label provenance

The project contains multiple types of geographic labels.

The original `Town` field is derived from the MassGIS school shapefile and therefore reflects a **school-location town label**.

It should not automatically be treated as the canonical USPS postal-place name.

The Nov-16 follow-up therefore preserves separate fields where possible:

```text
School_Town_Label
Postal_Place
Display_Place
Postal_Place_Source
Label_Audit_Flag
```

For example, ZIP `01434` is displayed as:

```text
Postal/display place: DEVENS
School-town label: AYER
```

This difference is retained rather than silently overwritten.

---

# 15. Current clustering audit

The participation-retained PCA model uses the first three PCs for the main clustering sensitivity analysis.

KMeans was evaluated from:

```text
k = 2 through k = 12
```

using:

- silhouette score,
- inertia / within-cluster sum of squares,
- Calinski-Harabasz score,
- Davies-Bouldin score,
- minimum cluster size,
- maximum cluster size,
- initialization stability.

The corrected results show:

```text
k=2 silhouette ≈ 0.401
k=3 silhouette ≈ 0.358
k=4 silhouette ≈ 0.375
k=5 silhouette ≈ 0.327
...
k=12 silhouette ≈ 0.284
```

The k=2 solution remains the strongest global solution by silhouette and is perfectly stable across tested initializations.

However, k=3 is useful as an interpretable multi-group segmentation because its cluster sizes remain substantial:

```text
127
208
76
```

By contrast, k=4 through k=6 each produce a three-observation cluster, k=7 and k=8 produce two-observation clusters, and k=9 onward produces singleton clusters.

This indicates that higher-k solutions increasingly isolate unusual observations rather than revealing evenly populated statewide groups.

---

# 16. Tiny-cluster audit

The tiny-cluster audit is now generated reproducibly by:

```text
Analysis/post_nov16_gerber_followup.py
```

and saved as:

```text
Analysis/final_results_2024/post_nov16_followup/
17_tiny_cluster_members_k4_to_k12.csv
```

The persistent small-cluster observations are:

```text
02032 WALPOLE
02673 YARMOUTH
01301 GREENFIELD
01434 DEVENS
```

Walpole and Yarmouth repeatedly form a tiny subgroup across higher values of k.

Greenfield joins them at k=4, k=5, and k=6.

Devens becomes a singleton in sufficiently high-k solutions because of its extreme PC3 value.

For example, the k=4, k=5, and k=6 three-observation cluster is consistently:

```text
01301 GREENFIELD
02032 WALPOLE
02673 YARMOUTH
```



At k=7 and k=8, Walpole and Yarmouth form a two-observation cluster.

By k=9, Devens becomes a separate singleton.

The correct interpretation is therefore that these tiny clusters are largely **persistent multivariate outliers**, not necessarily separate substantive statewide population segments.

---

# 17. KDE outlier diagnostic

Kernel Density Estimation is also applied in three-dimensional PC1-PC2-PC3 space as an independent multivariate unusualness diagnostic.

The cross-validated selected bandwidth is:

```text
0.625
```

High KDE outlier score means the observation lies in a relatively sparse region of the three-dimensional PCA space.

Important examples include:

```text
01434 DEVENS
02032 WALPOLE
02673 YARMOUTH
01105 SPRINGFIELD
01301 GREENFIELD
```

Walpole and Yarmouth are extreme mainly on PC2.

Devens is qualitatively different: its PC3 value is approximately:

```text
7.92
```

which is exceptionally large.

The overlap between KDE outliers and the recurring tiny KMeans clusters supports interpreting the small clusters as outlier-driven fragmentation.

---

# 18. Devens audit caveat

ZIP/ZCTA `01434` requires special caution.

The record combines:

- unusually high median family income,
- relatively low ACS broadband subscription,
- relatively strong school attainment,
- very high PC3,
- and a relatively small ACS household denominator.

Its profile is unusual enough that it should be treated first as a data-quality / small-denominator audit case before substantive interpretation.

The follow-up analysis therefore includes:

```text
08_ayer_devens_shirley_comparison.csv
13_pc3_geographic_map_refined.png
15b_pca_kde_density_outlier_map.png
19_k3_geographic_clusters_with_kde_outliers.png
```

to help inspect the observation in context.

---

# 19. Reproducibility files

The main corrected / audited files are:

```text
Analysis/build_mcas_zip_dataset_v5.py

Analysis/school_zip_manual_corrections.csv

Analysis/final_results_2024/data_corrected/
master_acs_mcas_2024_corrected_412.csv

Analysis/final_results_2024/data_corrected/
primary_analysis_C_math_ela_attainment_corrected_411.csv

Analysis/final_results_2024/data_corrected/
primary_analysis_exclusions_corrected.csv

Analysis/post_nov16_gerber_followup.py

Analysis/post_gerber_pc3_extension.py
```

The primary Nov-16 follow-up output directory is:

```text
Analysis/final_results_2024/post_nov16_followup/
```

Important outputs include:

```text
01_k2_to_k12_3pc_metrics.csv
02_k2_to_k12_initialization_stability.csv
03_k3_k4_k5_cluster_profiles.csv
04_k3_k4_k5_zip_assignments.csv
05_cluster_labels_to_investigate.csv
06_kmeans_model_selection_grid.csv
06b_pca_kde_bandwidth_cv.csv
06c_pca_kde_outlier_review.csv
07_zip_coordinate_town_label_audit.csv
08_ayer_devens_shirley_comparison.csv
09_MISMATCH_MAP_METHODOLOGY.md
10a_k2_to_k12_silhouette.png
10b_k2_to_k12_inertia_elbow.png
11_k3_pc1_vs_pc3.png
11_k4_pc1_vs_pc3.png
11_k5_pc1_vs_pc3.png
12_k5_participation_3d_triplot.html
13_pc3_geographic_map_refined.png
14_acs_broadband_subscription_map.png
15_acs_broadband_subscription_map.html
15b_pca_kde_density_outlier_map.png
16_nov16_followup_enriched_411.csv
17_tiny_cluster_members_k4_to_k12.csv
18_k3_pc1_pc2_pc3_3d.png
19_k3_geographic_clusters_with_kde_outliers.png
00b_participation_10_feature_pca_loadings.csv
00c_participation_10_feature_pca_explained_variance.csv
20_k3_pc1_pc2_biplot.png
21_k3_pc1_pc3_biplot.png
22_k2_participation_3d_triplot.html
23_k3_participation_3d_triplot.html
```

---

# 20. Outstanding audit work

The structural pipeline has been validated, but the full data audit is not yet considered completely closed.

Remaining items are:

1. **Classify the 34 MCAS organization codes absent from MassGIS.**
   - Determine whether they represent closed schools, newly opened schools, renamed organizations, charter/network coding differences, special schools, or other ID mismatches.
   - Do not assign ZIPs without authoritative evidence.

2. **Document the 3 relevant multi-ZIP school IDs.**
   - Determine why each school ID maps to more than one MassGIS ZIP.
   - Preserve exclusion unless a defensible single-location assignment can be established.

3. **Quantify subject and geographic impact of the 254 excluded MCAS rows.**
   - Current overall exclusion rate is approximately 2.59%.
   - Further work can test whether exclusions are concentrated in particular regions or school types.

4. **Retain explicit provenance for manual corrections.**
   - Any future school-location correction should be added to the correction CSV with original value, corrected value, reason, and source.
   - Corrections should never be silently embedded in downstream datasets.

5. **Do not delete older pipeline outputs until the corrected lineage is fully documented and committed.**

---

# 21. Methodological limitations

The main limitations that should accompany any substantive interpretation are:

### School-location aggregation

MCAS performance is aggregated to physical school ZIP, not student residence ZIP.

Therefore, the result represents characteristics associated with areas in which schools are located, not necessarily the residential characteristics of the students attending those schools.

### ZIP versus ZCTA

School ZIP codes are joined to Census ZCTAs by shared five-digit code.

ZIPs and ZCTAs are related but not identical geographic concepts.

### ACS sampling uncertainty

ACS 5-year estimates are survey estimates.

Small ZCTAs may have substantial sampling uncertainty and can generate unstable ratios or unusual PCA values.

Margins of error are not currently incorporated directly into clustering.

### Broadband interpretation

The ACS broadband measure reflects household subscription/adoption, not infrastructure availability.

### Unsupervised clusters

KMeans clusters are exploratory descriptive groupings.

There is no ground-truth class label, and the optimal number of clusters cannot be determined from one metric alone.

Silhouette, inertia, stability, cluster size, geography, and substantive interpretability should be considered jointly.

### Outliers

Observations that form very small clusters should not automatically be treated as substantively distinct community types.

The current results show that several higher-k clusters are driven by recurring multivariate outliers.

---

# 22. Current defensible interpretation

The corrected data pipeline supports the following working interpretation:

- the school-location ZIP merge is structurally valid for **1,309 safely matched organization codes**;
- **37 relevant school IDs** are excluded because they cannot currently be assigned safely to exactly one MassGIS ZIP;
- those exclusions represent **254 of 9,805 filtered MCAS rows, or approximately 2.59%**;
- the Pioneer Charter School of Science `01249` value is an identifiable source inconsistency and is explicitly corrected to Everett ZIP `02149`;
- the corrected MCAS dataset contains **412 unique school-location ZIPs**;
- all **412 / 412** match valid 2024 ACS ZCTAs in the cached ACS extract;
- all **412 / 412** match Census Gazetteer coordinates;
- the final primary complete-case analysis contains **411 ZIP/ZCTAs**, with `02111` excluded only because median family income is missing;
- the correction does not materially change the primary PCA/clustering findings;
- k=2 remains the strongest broad global clustering solution;
- k=3 is a defensible exploratory multi-group solution because it retains three substantial clusters;
- higher-k solutions increasingly isolate recurring multivariate outliers rather than forming evenly sized statewide segments.

These findings should be treated as exploratory evidence about geographic patterns in digital access, socioeconomic conditions, and school-level educational outcomes—not as causal conclusions about individual students or households.
