# Reference data for the systemic risk scores

`who_cvd_calibration.csv`: recalibration parameters for the 2019 WHO
cardiovascular risk models (Kaptoge et al., Lancet Glob Health 2019;
doi:10.1016/S2214-109X(19)30318-3), by GBD region or country, sex and year.
Exported from the MIT-licensed R package WHORiskCalculator 1.0.0
(https://github.com/cran/WHORiskCalculator), whose authors fitted them to
GBD 2017 incidence and NCD-RisC risk factor levels and took them from the
WHO working group's Stata program `whocvdrisk`.

`tests/who_stata_reference.csv` (in the tests folder) holds that package's
200 reference results from the Stata program; the Python port in
`diagnosis/systemic_risk.py` is tested against every one.
