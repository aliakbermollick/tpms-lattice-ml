# Figures

Figures from the paper *Machine-learning-enabled computational–experimental framework for structure–property mapping in
TPMS lattice structures* (Mollick et al., The International Journal of Advanced Manufacturing Technology, 2026,
https://doi.org/10.1007/s00170-026-19415-5), with short descriptions. The paper is open access under the
[Creative Commons Attribution 4.0 licence](https://creativecommons.org/licenses/by/4.0/); the figures are reproduced
from it under that licence and credited to the original authors.

## Fig. 1: Workflow
![Workflow](Fig1_workflow.png)

The study starts from finite-element simulations of five TPMS families, which produce the dataset. Machine-learning
surrogates are trained on it and then used for inverse design, SHAP interpretation and Bayesian optimization.
Selected designs are printed and compression tested to check the predictions.

## Fig. 3: Model accuracy
![Parity plots](Fig3_parity_plots.png)

Predicted versus simulated values for the two best surrogates, GPR and the Stacked Ensemble. Panels (a, b) show
Young's modulus and panels (c, d) show specific stiffness. Points close to the dashed line mean good agreement.

## Fig. 4: Which parameters matter (SHAP)
![SHAP, Young's modulus](Fig4a_shap_youngs_modulus.png)
![SHAP, specific stiffness](Fig4b_shap_specific_stiffness.png)

Average SHAP importance of wall thickness and the three unit-cell sizes in each TPMS family, for the Stacked
Ensemble model: (a) Young's modulus, (b) specific stiffness. A longer bar means a stronger influence on the prediction.

## Fig. 5: Bayesian optimization across all families
![Bayesian optimization](Fig5_bayesian_optimization_global.png)

One optimization run for Young's modulus with the Stacked Ensemble. (a) The value of each evaluated design and the
best found so far. (b) The best value as a fraction of the final best, which reaches 1 at iteration 26.
(c) Which families and parameter values the search sampled. (d) The sequence of choices over the 100 iterations.

## Supplementary figures (S1-S21)

The supplementary figures on the dataset, the models, SHAP and Bayesian optimization. Figures on the printed specimens are not included.

### Fig. S1
![S1](SI/FigS01_hist_E_by_family.png)

Distribution of Young's modulus within each TPMS family: (a) Diamond, (b) Gyroid, (c) Lidinoid, (d) Schwarz, (e) SplitP.

### Fig. S2
![S2](SI/FigS02_hist_specific_stiffness_by_family.png)

Distribution of specific stiffness within each family, in the same order as the previous figure.

### Fig. S3
![S3](SI/FigS03_hist_all_designs.png)

Distribution of (a) Young's modulus and (b) specific stiffness over all 270 simulated designs.

### Fig. S4
![S4](SI/FigS04_boxplots_by_family.png)

Box plots of (a) Young's modulus and (b) specific stiffness for the five families.

### Fig. S5
![S5](SI/FigS05a_spearman_diamond.png)
![S5](SI/FigS05b_spearman_gyroid.png)
![S5](SI/FigS05c_spearman_lidinoid.png)
![S5](SI/FigS05d_spearman_schwarz.png)
![S5](SI/FigS05e_spearman_splitp.png)

Spearman rank correlation between the geometry parameters and the two properties, one matrix per family: (a) Diamond, (b) Gyroid, (c) Lidinoid, (d) Schwarz, (e) SplitP.

### Fig. S6
![S6](SI/FigS06_parity_all_models_E.png)

Predicted versus simulated Young's modulus for all seven models (DT, RF, GB, GPR, ANN, DNN, SE), test set.

### Fig. S7
![S7](SI/FigS07_parity_all_models_specific_stiffness.png)

Predicted versus simulated specific stiffness for the same seven models, test set.

### Fig. S8
![S8](SI/FigS08_diagnostics_DT.png)

Decision Tree: learning curves and residual plots for Young's modulus and specific stiffness.

### Fig. S9
![S9](SI/FigS09_diagnostics_RF.png)

Random Forest: learning curves and residual plots for both properties.

### Fig. S10
![S10](SI/FigS10_diagnostics_GB.png)

Gradient Boosting: learning curves and residual plots for both properties.

### Fig. S11
![S11](SI/FigS11_diagnostics_GPR.png)

Gaussian Process Regression: learning curves and residual plots for both properties.

### Fig. S12
![S12](SI/FigS12_diagnostics_ANN.png)

Artificial Neural Network: learning curves and residual plots for both properties.

### Fig. S13
![S13](SI/FigS13_diagnostics_DNN.png)

Deep Neural Network: learning curves and residual plots for both properties.

### Fig. S14
![S14](SI/FigS14_diagnostics_SE.png)

Stacked Ensemble: learning curves and residual plots for both properties.

### Fig. S15
![S15](SI/FigS15a_shap_bars_GPR_E.png)
![S15](SI/FigS15b_shap_bars_GPR_specific_stiffness.png)

Mean absolute SHAP value of t, UCx, UCy and UCz in each family for the GPR model: (a) Young's modulus, (b) specific stiffness.

### Fig. S16
![S16](SI/FigS16a_shap_beeswarm_SE_E.png)
![S16](SI/FigS16b_shap_beeswarm_SE_specific_stiffness.png)

SHAP beeswarm plots for the Stacked Ensemble: each dot is one design, colored by the parameter value: (a) Young's modulus, (b) specific stiffness.

### Fig. S17
![S17](SI/FigS17a_shap_beeswarm_GPR_E.png)
![S17](SI/FigS17b_shap_beeswarm_GPR_specific_stiffness.png)

SHAP beeswarm plots for the GPR model: (a) Young's modulus, (b) specific stiffness.

### Fig. S18
![S18](SI/FigS18_BO_global_SE_specific_stiffness_a.png)
![S18](SI/FigS18_BO_global_SE_specific_stiffness_b.png)
![S18](SI/FigS18_BO_global_SE_specific_stiffness_c.jpeg)
![S18](SI/FigS18_BO_global_SE_specific_stiffness_d.jpeg)

Bayesian optimization over all families for specific stiffness with the Stacked Ensemble: (a) evaluated values and best so far, (b) best value as a fraction of the final best, (c) sampled families and parameters, (d) sequence of choices.

### Fig. S19
![S19](SI/FigS19_BO_global_GPR_E_a.png)
![S19](SI/FigS19_BO_global_GPR_E_b.png)
![S19](SI/FigS19_BO_global_GPR_E_c.jpeg)
![S19](SI/FigS19_BO_global_GPR_E_d.jpeg)

Bayesian optimization over all families for Young's modulus with the GPR model, panels (a) to (d) as in the previous figure.

### Fig. S20
![S20](SI/FigS20_BO_global_GPR_specific_stiffness_a.png)
![S20](SI/FigS20_BO_global_GPR_specific_stiffness_b.png)
![S20](SI/FigS20_BO_global_GPR_specific_stiffness_c.jpeg)
![S20](SI/FigS20_BO_global_GPR_specific_stiffness_d.jpeg)

Bayesian optimization over all families for specific stiffness with the GPR model, panels (a) to (d).

### Fig. S21
![S21](SI/FigS21_BO_single_family_Gyroid_SE_E_a.png)
![S21](SI/FigS21_BO_single_family_Gyroid_SE_E_b.png)
![S21](SI/FigS21_BO_single_family_Gyroid_SE_E_c.jpeg)
![S21](SI/FigS21_BO_single_family_Gyroid_SE_E_d.jpeg)

Bayesian optimization restricted to the Gyroid family for Young's modulus with the Stacked Ensemble, panels (a) to (d).
