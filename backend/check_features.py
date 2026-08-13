import pandas as pd
from src.preprocessing.cleaner import preprocess_f1_data
from src.features.pipeline import FeaturePipeline

df = preprocess_f1_data('../Data/results.csv', '../Data/races.csv', '../Data/drivers.csv', '../Data/circuits.csv', verbose=False)
fp = FeaturePipeline()
df_feat = fp.fit_transform(df)

# Check test set coverage
test_df = df_feat[df_feat['season'] >= 2023]
print(f"Test set size: {len(test_df)}")
print(f"q1_best_gap coverage: {test_df['q1_best_gap'].notna().sum()} / {len(test_df)} ({100*test_df['q1_best_gap'].notna().mean():.1f}%)")
print(f"q1_best_gap mean (non-null): {test_df['q1_best_gap'].mean():.4f}")
print(f"q1_best_gap median (non-null): {test_df['q1_best_gap'].median():.4f}")
