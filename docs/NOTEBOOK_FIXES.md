# Fixes for the Colab notebook

The notebook was run from start to finish outside Colab on November 25, 2026 (`docs/notebook_run/`). It ran with no errors. The fixes below are about how results are shown, not about the results themselves. None of them changes a model or a number.

## Fix 1: the SHAP waterfall and force plots show scaled values

**Problem:** in Section 5.1, part 4, the plots label features with standardised values, for example `1.666 = age` and `3.195 = avg_glucose_level`. The patient is really 81 years old with glucose 250.89. A panel will read "1.666" as the age.

**Fix:** in Section 5.1, part 4, replace the `lr_explanation = shap.Explanation(...)` block and the `shap.force_plot(...)` call with:

```python
# Show age, glucose and BMI in their real units (the SHAP values do not change)
scaler = final_lr_pipeline.named_steps["preprocessor"].named_transformers_["num"]
shown = X_test_lr_trans[sample_idx].copy()
shown[:3] = scaler.inverse_transform(X_test_lr_trans[[sample_idx], :3])[0]
shown = np.round(shown, 2)

lr_explanation = shap.Explanation(
    values=shap_values_lr[sample_idx],
    base_values=base_value_lr,
    data=shown,
    feature_names=clean_feature_names,
)

plt.figure(figsize=(10, 6))
shap.plots.waterfall(lr_explanation, max_display=10, show=False)
plt.title(f"Local SHAP Waterfall Plot: Stroke Patient id {df.loc[X_test.index[sample_idx], 'id']}")
plt.tight_layout()
plt.show()

shap.force_plot(
    base_value_lr,
    shap_values_lr[sample_idx],
    pd.Series(shown, index=clean_feature_names),
    matplotlib=True,
    show=True,
)
```

**Check:** the fixed plot (`docs/notebook_run/figures/fig_12b_shap_waterfall_lr_fixed.png`) shows `81 = age` and `250.89 = avg_glucose_level`. Every SHAP bar is the same as before (+2.24, +0.68, +0.31, …).

## Fix 2: "Test Row #231" is a position, not a patient number

**Problem:** `sample_idx` is the position in the shuffled test set. The patient is dataset row 220, with **id 20463**. The title "Test Row #231" can't be traced back to the CSV.

**Fix:** use the patient id in titles and text, as in Fix 1: `df.loc[X_test.index[sample_idx], 'id']`.

## Fix 3: don't compare LR and RF SHAP sizes directly

**Problem:** in the triangulation table (Section 5.2), the LR values are in log-odds (LinearExplainer), while the RF values are in probability units (TreeExplainer's default for classifiers). For example, LR age is 1.14 and RF age is 0.22. These numbers are not on the same scale.

**Fix:** compare only the **ranks** between the two models. Add this sentence under Table 4.x: "Mean |SHAP| is in log-odds for Logistic Regression and in probability units for Random Forest, so only the rankings are compared across models."

## Note: Random Forest overfits (for Chapter 4.3)

The RF learning curve (`fig_05_learning_curves.png`) shows a training ROC-AUC of about 1.00 against a validation ROC-AUC of about 0.83. That fits the thesis's own definition of high variance (Section 3.7.4). LR's training and validation curves meet at about 0.84–0.85, so LR is stable.
