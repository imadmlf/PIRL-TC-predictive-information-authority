# Experimental results

The original summary, day, seed, chapter, bootstrap, training and reproducibility records are separated into `tables/`, `training_logs/` and `reproducibility/`. Two original episode CSVs are preserved as byte-exact chunks to accommodate connector transport limits; run `python results/restore_tables.py` to reconstruct and verify them. Historical results are not overwritten by new notebook runs. The GitHub migration replay verification is an additional diagnostic, not a new training campaign.
