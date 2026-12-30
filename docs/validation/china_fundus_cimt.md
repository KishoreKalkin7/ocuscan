# Photo-based heart model: China-Fundus-CIMT validation

**Result: the photos did not add to age and sex, so no photo-based heart model is used in the app.**

## Data

China-Fundus-CIMT (Guo et al., *Scientific Data* 2025; figshare 10.6084/m9.figshare.27907056, CC0). It has fundus photos of both eyes and carotid intima-media thickness (CIMT) measured by ultrasound. A CIMT of 0.9 mm or more marks a thickened carotid wall, an early sign of atherosclerosis. All 2,903 patients (5,806 photos) were used: 2,054 thickened and 849 normal, ages 13 to 86.

## Method

`python -m tools.train_systemic --cimt DATA --repeats 3 --permutations 199`

- Photo features: the frozen OcuScan encoder, averaged over both eyes and reduced by PCA inside each training fold.
- Compared models: logistic regression on age and sex, against the same with the photo features added.
- Validation: 5-fold patient-level cross-validation repeated 3 times, a paired bootstrap of the AUC gain, and a permutation test that shuffles the photo features between patients.

## Results

| | AUC, age and sex | AUC, age, sex and photos | Gain (95% CI) |
| :--- | :--- | :--- | :--- |
| Cross-validation (2,903 patients, 2054 thickened) | 0.853 (0.837-0.867) | 0.849 (0.833-0.864) | -0.004 (-0.007 to -0.001) |
| Official test split (100 patients) | 0.945 (0.9-0.981) | 0.937 (0.886-0.977) | -0.008 (-0.027 to +0.007) |

Permutation test with 199 shuffles: p = 0.395. Calibration slope: 1.03 for age and sex, 0.94 with the photos. Adding the photos made the model slightly worse, not better.

A first run on 2,035 of the patients (from an interrupted download) gave the same answer: 0.849 against 0.845, permutation p = 0.06.

Further checks on the first 2,035 patients (5-fold cross-validation):

- Age alone: AUC 0.841.
- Photos alone: AUC 0.765 with 32 PCA components, 0.773 with 128.
- Age, sex and photos with 128 components: AUC 0.825.
- Gradient boosting, age and sex: AUC 0.836. Adding the photos: 0.826.
- The photo features estimate age with a correlation of 0.80 and a mean error of 5.9 years.

## Interpretation

The photos carry systemic information, but on this dataset it is almost all information that age already provides. A network fine-tuned end to end might do slightly better; that was not run on a CPU. The app therefore keeps the WHO 2019 cardiovascular risk model as its heart result. The trained model failed its added-value test, so the app's gate would refuse it, and it is not shipped.
