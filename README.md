# Who Does the Work, and Who Decides?

Supplementary materials | December 2026

[Manuscript (PDF)](Cognitive_Labor_Manuscript.pdf) · [Editable Markdown](Cognitive_Labor_Manuscript.md)

This study compares automation share and AI autonomy across 941 matched O*NET task IDs. The primary analysis uses global monthly summaries for April–October 2026. The Markdown file embeds the chart for offline use. Some Markdown viewers block embedded images. The same chart appears below and in the PDF.

![Monthly correlations](monthly.png)

## Evidence guide

All paths below are relative to results/.

- Table 1 and Figure 1 — broad_bootstrap.csv, platform_robustness.csv, range_sensitivity.csv
- Table 2 — occupation_context/correlations.csv, context_quartiles.csv and paired_context_contrasts.csv in the same folder
- Table 3 — task_functions/within_occupation_contrasts.csv
- Table 4 — task_functions/task_group_cv_summary.csv and task_group_cv.csv
- Sensitivity analysis — task_functions/reversal_taxonomy_sensitivity.csv

## Reproduce the results

Use Python 3.12. From the repository root, run the following in a fresh virtual environment.

```sh
python -m pip install -r requirements.txt
python reproduce.py
python audit.py
```

The replay decompresses six O*NET files in temporary storage, checks their hashes, runs five scripts and compares 32 generated CSV/JSON outputs and three copied inputs. Expected output is 35 comparisons passed. Numerical tolerances are 1e-9 relative and 1e-10 absolute. Use --out with a new folder name on subsequent runs. Compare the audit with audit.txt. The file manifest covers the packaged release before any separately supplied attachments.

Optional PDF rendering uses python render.py with ReportLab and Linux DejaVu fonts installed at the paths in that script. The supplied renderer expects the current five-page structure. Statistical text is manually curated.

## Rebuild the compact inputs

In a separate working copy, use sources.json to retrieve the pinned files under these local names. Follow source terms for access and storage.

- raw/wb/ — tasks.csv, worker.csv, expert.csv, onet_tasks.tsv (the latter is the decompressed O*NET Task Statements.txt)
- raw/aei/ — manifest.json, 1p_api.csv, claude_ai.csv, claude_code.csv

Run `python build.py --raw raw --out results` in that copy, followed by `python reproduce.py`. The original raw downloads are excluded. The extraction audit records the earlier input checks. The latest review began with compact data.

## Data definitions and provenance
AEI release-2026-10 v1.0, commit 031142a, global published task metrics (April–October 2026); 54,218 available source/task/month rows; fixed sample 941 task IDs across 353 O*NET SOC codes, 21 complete cells per task. The claude_ai source includes Claude chat and Cowork. API samples single exchanges; Code and claude_ai have different session units. No user-level claims. O*NET 30.2 work-context/activity ratings and taxonomy; WORKBank (2025) survey aggregates for an exact 229-task subset with >=2 distinct expert raters. Task and occupation IDs are category labels, not verified user jobs. Data are rounded, filtered, and selectively published. No missing metric is set to zero.

Automation is a classifier-derived share of non-none collaboration classifications (directive or feedback loop). Autonomy is the mean classifier 1–5 assessment of discretion in task completion. Neither is observed cognitive labor or replacement of paid work. The O*NET taxonomy is used in the AEI task classifier itself, so taxonomy prediction is not independent measurement validation. Occupational source ratings are distinct from AEI, but ecological and noncausal.

## Attribution
Anthropic (2026), Anthropic Economic Index data (release-2026-10, v1.0), CC BY: https://huggingface.co/datasets/Anthropic/EconomicIndex
Shao et al. (2025), Future of Work with AI Agents: Auditing Automation and Augmentation Potential across the U.S. Workforce, https://arxiv.org/abs/2506.06576 ; WORKBank https://huggingface.co/datasets/SALT-NLP/WORKBank
O*NET® 30.2 Database by the U.S. Department of Labor, Employment and Training Administration, CC BY 4.0: https://www.onetcenter.org/database.html ; https://www.onetcenter.org/license_db.html
Source data have been filtered, joined, aggregated and transformed here. Source license terms remain applicable. No endorsement by the original data providers is implied.
