# What Drives the Price of a Used Car?

**Notebook:** [PA2_WhatDrivesThePriceOfACar.ipynb](PA2_WhatDrivesThePriceOfACar.ipynb)

## Business problem
Used-car dealerships make money by buying vehicles (at auction or as trade-ins) and reselling them at a margin. Profit depends on **buying vehicles that are in demand at the optimal price** and **selling them quickly at the highest price buyers will pay**. A car priced too high sits on the lot and ties up cash, and a car priced too low gives away margin.

The dealership wants to know **which vehicle attributes buyers pay more (or less) for, and by how much**, so it can stock the vehicles buyers value most and price them attractively while still maximizing profit.

**Data problem:** a supervised regression problem with an inference goal. We predict `log(price)` from vehicle attributes, then interpret the model to rank and quantify the drivers of price. The project follows the **CRISP-DM** process.

## Data
* Craigslist used-car listings from Kaggle: **426,880 rows × 18 columns**.
* **Data quality issues found:** 32,895 listings priced at \$0, 46,315 under \$1,000 and a maximum of \$3.74 billion; odometer readings of 0 (1,965) up to 10 million miles; 12,383 cars older than 1990; 115 of the 133 model-year-2022 listings with an implausible price or mileage; and 127,371 listings (30%) re-posted in another region.
* **Cleaning:**
  * Removed re-posted duplicates (174,205 rows).
  * Kept prices from \$1,000 to \$150,000, model years 1990–2021 and odometer readings of 500–300,000 miles.
  * Dropped `id`, `VIN`, `region`, `model` and `size` (identifiers, free text, 72% missing).
  * A blanket `dropna()` would have kept only 8.2% of rows, so missing categories became an `'unknown'` level instead.
* **Final dataset:** **208,559 listings**.
* **Engineered features:** `age = 2021 − year`, the target `log(price)`, and `brand_segment` / `brand_origin` groups of the 42 manufacturers.

## Approach
| Step | What was done |
|---|---|
| Exploration | Missing values, zero and placeholder values, outliers, distributions, cardinality; scatter plots (numeric vs. numeric), bar and box plots (categorical vs. price), correlation matrix; depreciation by brand group (pandas and seaborn) |
| Statistics | Descriptive summaries of the cleaned data. Seven hypotheses checked with correlations, median price comparisons and single-feature R², then re-checked with the model's coefficients |
| Preprocessing experiments | **Missing values:** `'unknown'` category (CV RMSE 0.437) vs. `SimpleImputer` (0.445), `IterativeImputer` (0.447) and `KNNImputer` (0.448). **Encoding:** one-hot (0.432) vs. ordinal (0.437), brand groups (0.444) and target encoding (0.446). The lowest-error options were kept |
| Feature selection | Forward sequential feature selection, Lasso and permutation importance |
| Modeling | Baseline, Linear Regression, **Ridge** (grid search over polynomial degree 1–4 × alpha) and **Lasso** (grid search over alpha), with 5-fold cross-validation and an 80/20 train/test split. Scikit-learn pipelines: `PolynomialFeatures` → `StandardScaler` for numeric features, and `OneHotEncoder` with reference levels for categorical features |
| Interpretation | Coefficients converted to % premiums or discounts vs. a reference car (Ford, gas, automatic, 4-cylinder, FWD sedan, good condition, clean title, white, California), plus depreciation curves and permutation importance |

**Evaluation metric: RMSE of log(price).**
* On the log scale, errors are **relative**: a \$2,000 miss on a \$4,000 car counts more than on a \$60,000 car, which matches how a dealer thinks about margin.
* RMSE also **penalizes large mispricings** more than small ones.
* R², MAE (\$) and median % error are reported for non-technical readers.

## Model results (test set)
| Model | CV RMSE | Test RMSE | Test R² | MAE (\$) | Median % error |
|---|---|---|---|---|---|
| **Ridge (degree 4, α = 0.1)** | 0.419 | **0.417** | **0.76** | **\$4,214** | **20.9%** |
| Linear regression (all features) | 0.432 | 0.431 | 0.74 | \$4,334 | 21.7% |
| Lasso (tuned) | 0.432 | 0.431 | 0.74 | \$4,335 | 21.7% |
| Linear regression (age + mileage) | 0.608 | 0.610 | 0.48 | \$6,649 | 37.6% |
| Baseline (predict average) | 0.846 | 0.848 | 0.00 | \$9,532 | 54.0% |

* **Ridge is the final model.** It roughly halves the baseline's error and explains about three-quarters of the variation in log price.
* **No overfitting:** cross-validation and test scores agree within about 0.002 for every model.

![Model comparison](images/model_comparison.png)

## Hypotheses tested
| # | Hypothesis | Descriptive check (raw medians) | Model effect (all else equal) | Verdict |
|---|---|---|---|---|
| H1 | Older vehicles sell for less | correlation −0.65 | **−6.2% per year** | ✅ Supported |
| H2 | Higher mileage lowers price, even at the same age | negative in all 28 age groups | **−4.5% per 10K miles** | ✅ Supported |
| H3 | Diesel sells at a premium over gas | +145% | **+95%** | ✅ Supported |
| H4 | Pickups/trucks and 4WD command a premium | pickup +156%, 4WD +90% | pickup **+39%**, truck **+36%**, 4WD **+31%** | ✅ Supported |
| H5 | Better condition means a higher price | fair −66%, excellent +29% | fair **−40%**, excellent **+15%** (vs. good) | ✅ Supported |
| H6 | Branded titles sell at a discount | rebuilt −17%, salvage −37% | rebuilt **−21%**, salvage **−26%** | ✅ Supported |
| H7 | Paint color matters little | explains 2.8% of price variation on its own | within ±5%; least important of 12 features | ✅ Supported |

The raw gaps are much larger than the model's effects because features overlap: a diesel is often a 4WD pickup, and a "like new" car is usually young. The recommendations therefore rely on the model rather than simple averages.

## Key findings
1. **Age and mileage set the baseline.**
   * A car loses about **6% of its value per year** and **4–5% per 10,000 miles**. These are the two most important drivers.
   * Value drops fastest in the first 10 years.
2. **Capability sells.** With everything else equal:
   * **Diesel +95%** vs. gas
   * **8 cylinders +48%** (6 cylinders +19%) vs. 4
   * **Pickup +39%**, truck +36% and SUV +14% vs. a sedan
   * **4WD +31%** vs. FWD
3. **Condition is a cliff, not a ladder.** *Fair* condition costs about **40%** vs. *good*, while *excellent* or *like new* adds only **13–15%**.
4. **Title history costs money:** rebuilt titles **−21%**, salvage **−26%**.
5. **Brand matters.**
   * Lexus (+42%), Toyota (+22%), GMC (+14%) and Ram (+10%) carry premiums over a comparable Ford.
   * Dodge, VW, Nissan, Hyundai, Chrysler and Kia sell 12–19% lower.
6. **Japanese brands hold their value best:** on raw listings they lose about 11% per year, vs. 12–13% for American, Korean and German brands and 14% for other European brands. Luxury brands lose value faster than mass-market brands.
7. **Paint color does not matter** (within ±5%). It is the least important attribute and the last one added by forward feature selection.

![Feature importance](images/feature_importance.png)
![Attribute premiums](images/attribute_premiums.png)
![Brand premiums](images/brand_premiums.png)
![Depreciation curves](images/depreciation_curves.png)
![Depreciation by brand group](images/depreciation_by_brand_group.png)

## Recommendations for the dealership
1. **Stock more trucks, 4WD and diesel vehicles.** They carry the largest premiums that purchasing decisions can control.
2. **Value trade-ins and auction buys at about −6% per year of age and −4.5% per 10,000 miles,** and favor younger, lower-mileage cars.
3. **Spend reconditioning money on cars below "good" condition.** Fair → good is worth about 40%; good → excellent adds about 15%.
4. **Avoid branded titles** unless they are bought at least 25% below clean-title value.
5. **Favor brands that hold value:** Toyota, Lexus and Japanese brands in general, plus GMC and Ram among trucks. Buy discount brands only at prices that reflect their 12–19% gap, and expect luxury cars to lose value faster.
6. **Do not pay extra for paint color.**
7. **Use the Ridge model as a pricing check.** Its median error is about 21%, so it can flag over- or under-priced stock.

## Next steps
* Clean and add the vehicle **model/trim** (e.g., heavy-duty vs. light-duty trucks) to sharpen the diesel and brand premiums.
* Add a **dealer vs. private-seller** flag and **posting dates** (days on market, seasonality).
* Try the **non-linear and ensemble methods** covered later in the course, which can capture interactions such as brands that depreciate at different rates.
* **Retrain regularly** as market conditions change, and package the model as a simple pricing tool for auctions and trade-in desks.

## Limitations
* These are **asking prices** from Craigslist, not final sale prices.
* The effects are **associations** after controlling for the listed attributes, not proven causes. Attributes not in the data (trim, options, accident history) may explain part of each effect.
* About 40% of listings did not report condition or cylinders. These are modeled as "unknown" rather than guessed.

## Repository structure
```
├── README.md                            # this summary
├── PA2_WhatDrivesThePriceOfACar.ipynb   # full CRISP-DM analysis (executed, with outputs)
├── data/
│   └── vehicles.csv                     # raw dataset (from the course starter files)
└── images/                              # charts saved by the notebook
```

To reproduce, run all cells in `PA2_WhatDrivesThePriceOfACar.ipynb` (about 3–5 minutes). Requires pandas ≥ 1.4, numpy, matplotlib, seaborn and scikit-learn ≥ 1.3 (for `TargetEncoder`).
