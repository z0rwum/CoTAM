# Gut Microbiome and Metabolomic Signatures for Machine Learning-Based Prediction of COPD Exacerbation Risk Across Clinical Cohorts

**Which biological signals carry over when the study population changes?** This project explores that question with gut metagenomes, faecal metabolites and blood metabolites from studies of chronic obstructive pulmonary disease (COPD).

Cohort I connects two comparisons. Its 57 participants each contributed a stool sample for both metagenomic and metabolomic profiling. The first comparison follows the microbes across sequencing platforms. The second follows the metabolites from stool to serum.

## What the cohorts share

<dl>
  <dt><strong>I ↔ II &nbsp;·&nbsp; Gut metagenomes</strong></dt>
  <dd>The two groups in <code>PRJNA562766</code> share 1,666 genome identifiers. CoTAM compares the proportion of reads mapped to each genome in cohort I and the 38 participants in cohort II. For cohort II, the analysis infers COPD status from sample codes and checks the group totals against the study supplement.</dd>
  <dt><strong>I ↔ III &nbsp;·&nbsp; Faecal and serum metabolites</strong></dt>
  <dd>The faecal panel covers 934 metabolites. The serum panel in <code>MTBLS9119</code> covers 484 measurements for 30 participants. Matching unique Human Metabolome Database identifiers links 166 compounds across the two panels before prevalence filtering.</dd>
</dl>

**The destination cohort determines the question.** In cohorts I and II, the model distinguishes people with COPD from controls. In cohort III, everyone has COPD, and the model distinguishes people who experience frequent exacerbations from those who do not.

A separate four-cohort design includes plasma from **OMIX011501**. Its annual outcome requires an event record linked to the baseline sample and at least 365 days of follow-up. The public plasma workbook reports a three-year outcome, so the public analysis uses cohorts I through III.

## How CoTAM compares cohorts

CoTAM filters features by prevalence, fills missing measurements within each reference group and expresses relative abundances as centered log ratios. Optimal transport measures how much the feature distributions differ between cohorts. These distances determine the weight of each shared measurement type in a gradient-boosted tree model.

CoTAM retains features selected in at least 70% of repeated fits on participant subsets. Two comparisons help isolate the contribution of each step. One combines the measured features directly. The other keeps the alignment and omits stability selection.

## Reading the results

The study tables group results by destination cohort and outcome. AUROC and precision–recall curves describe how well the model separates the groups. Calibration plots compare estimated probabilities with observed frequencies. Decision curves show how the balance of false alarms and missed cases changes across thresholds.
