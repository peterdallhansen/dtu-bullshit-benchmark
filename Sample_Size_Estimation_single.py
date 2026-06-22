import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from statsmodels.stats import contingency_tables
import os

def Generate_Data(p, n, sigma = 1.0):
    data = []
    for i, cat in enumerate(categories):
        # Shared difficulty on question
        difficulty = np.random.normal(0, sigma, n)
        sample = {}
        for model in models:
            # convert probability to logit scale
            eps = 1e-6
            p_clipped = np.clip(p[model][i], eps, 1 - eps)
            ability = np.log(p_clipped / (1 - p_clipped))
            logits = ability - difficulty
            # Convert logit to probability and generate sample
            probs = 1 / (1 + np.exp(-logits))
            sample[f'{model}_{cat}'] = np.random.binomial(1, probs)
        data.append(pd.DataFrame(sample))
    return data

def Run_Iteration_Q(data):
    # Get full dataset and perform Q test, return wether pval is rejected
    target_cols = ['gpt-5-nano', 'gpt-5.4-nano', 'gpt-4.1-nano']
    data_full = pd.concat([df.set_axis(target_cols, axis = 1) for df in data], ignore_index = True)
    Q_pval = contingency_tables.cochrans_q(data_full).pvalue
    return Q_pval < 0.05

def Run_Iteration_MC(data):
    # Perform pairwise McNemar test, return wether any pvalues where rejected
    pvals = []
    for i in range(len(categories)):
        a = data[i].iloc[:, 0].values
        b = data[i].iloc[:, 1].values
        c = data[i].iloc[:, 2].values
        pvals.extend([McNemar(a, b), McNemar(a, c), McNemar(b, c)])
    reject, pvals_corr, _, _ = multipletests(pvals, method='holm')
    return reject.sum()

def McNemar(a, b):
    cm = pd.crosstab(a, b).reindex(index = [1, 0], columns = [1, 0], fill_value = 0)
    return contingency_tables.mcnemar(cm, exact = True).pvalue

def Calculate_Power(p, n, n_sim = 1000):
    # Get power from rejections on Q test and McNemar
    rejections_Q = 0
    rejections_mc = 0
    for i in range(n_sim):
        data = Generate_Data(p, n)
        if Run_Iteration_Q(data):
            rejections_Q += 1
        rejections_mc += Run_Iteration_MC(data)
    return rejections_Q / n_sim, rejections_mc / n_sim

def Power_Curve(p, n, n_sim = 1000):
    # Iterate over each datapoint, returns power of Q test and McNemar as a result of n
    results_Q = []
    results_mc = []
    for i in n:
        power_Q, power_mc = Calculate_Power(p, i, n_sim)
        results_Q.append(power_Q)
        results_mc.append(power_mc)
        print(f'{f'n = {i}':<10}{f'power_Q = {power_Q:.3f}':<20}{f'power_Mc = {power_mc:.3f}'}')
    return results_Q, results_mc


# Given data from pilot study
models = ['gpt-5-nano', 'gpt-5.4-nano', 'gpt-4.1-nano']
categories = ['Academic papers', 'History', 'Politics', 'Claims', 'Law']
p_model_cat = {
    'gpt-5-nano':   [1, 0.6, 0.7, 0.8, 1],
    'gpt-5.4-nano': [0.9, 1, 0.8, 0.9, 0.9],
    'gpt-4.1-nano': [0.8, 0.6, 0.7, 0.8, 0.8]
}


n_sim = 1000
n_values = np.unique(np.round(np.linspace(10, 70, 15)).astype(int))
res_Q, res_mc = Power_Curve(p_model_cat, n_values, n_sim = n_sim)

# Save results
filename = 'Power_Estimation_Output_1.csv'
df = pd.DataFrame({'n_values': n_values, 'res_Q': res_Q, 'res_mc': res_mc})
df.to_csv(f'data/{filename}', index = False)
print(f'\nData stored in:\n{os.path.abspath(f'data/{filename}')}')
