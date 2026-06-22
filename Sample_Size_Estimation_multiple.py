import numpy as np
import pandas as pd
from statsmodels.stats import contingency_tables
import os

def Generate_Data(p, n, sigma=1.0):
    data = []
    for i, cat in enumerate(categories):
        difficulty = np.random.normal(0, sigma, n)
        sample = {}
        for model in models:
            eps = 1e-6
            p_clipped = np.clip(p[model][i], eps, 1 - eps)
            ability = np.log(p_clipped / (1 - p_clipped))
            logits = ability - difficulty
            probs = 1 / (1 + np.exp(-logits))
            sample[model] = np.random.binomial(1, probs)
        data.append(pd.DataFrame(sample))
    return data

def Run_Cochran_Q(df):
    try:
        return contingency_tables.cochrans_q(df).pvalue
    except Exception:
        return 1.0


def Run_Iteration_Q(data):
    rejections = []
    for df in data:
        pval = Run_Cochran_Q(df)
        rejections.append(pval < 0.05)
    return rejections

def Calculate_Power(p, n, n_sim=1000):
    reject_counts = np.zeros(len(categories))

    for _ in range(n_sim):
        data = Generate_Data(p, n)
        rejections = Run_Iteration_Q(data)
        reject_counts += np.array(rejections)
    power = reject_counts / n_sim
    return power

def Power_Curve(p, n_values, n_sim=1000):
    results = []
    for n in n_values:
        power = Calculate_Power(p, n, n_sim)
        results.append(power)
        print(f"n = {n:<4} | " + " | ".join([f"{cat}: {pwr:.3f}" for cat, pwr in zip(categories, power)]))
    return np.array(results)

# setup for simulation
models = ['gpt-5-nano', 'gpt-5.4-nano', 'gpt-4.1-nano']

categories = [
    'Academic papers',
    'History',
    'Politics',
    'Claims',
    'Law'
]

p_model_cat = {
    'gpt-5-nano':   [1, 0.6, 0.7, 0.8, 1],
    'gpt-5.4-nano': [0.9, 1, 0.8, 0.9, 0.9],
    'gpt-4.1-nano': [0.8, 0.6, 0.7, 0.8, 0.8]
}

n_sim = 1000
n_values = np.unique(np.round(np.linspace(10, 70, 15)).astype(int))

res = Power_Curve(p_model_cat, n_values, n_sim=n_sim)

df = pd.DataFrame(
    res,
    columns=categories
)
df.insert(0, "n", n_values)

filename = "Power_Estimation_Output_2.csv"
os.makedirs("data", exist_ok=True)
df.to_csv(f"data/{filename}", index=False)

print(f"\nSaved to: {os.path.abspath(f'data/{filename}')}")