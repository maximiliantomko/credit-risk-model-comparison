# Developed with assistance from ChatGPT (OpenAI)
# for generating supplementary descriptive statistics and results tables,
# and automatically exporting them in LaTeX format for the appendix.
# Reviewed and tested by the author.

from pathlib import Path
import pandas as pd
from datetime import date

project_dir = Path.cwd()
if project_dir.name in ['notebooks', 'src']:
    project_dir = project_dir.parent

processed_dir = project_dir / 'data' / 'processed'
evaluation_dir = project_dir / 'results' / 'model_evaluation'
portfolio_dir = project_dir / 'results' / 'portfolio_analysis'
appendix_dir = project_dir / 'results' / 'appendix'
appendix_dir.mkdir(parents=True, exist_ok=True)

# Write each table and an Overleaf file containing its caption and reference.
parts = [r'\clearpage', r'\appendix']

def section(title, label):
    if len(parts) > 2:
        parts.append(r'\clearpage')
    parts.extend([r'\section{' + title + '}', r'\label{' + label + '}'])


def export_table(table, filename, caption, label, decimals=3,
                 long=False, wide=False):
    path = appendix_dir / (filename + '.tex')
    if long:
        table.to_latex(path, index=False, escape=True,
                       float_format=lambda x: f'{x:.{decimals}f}',
                       longtable=True, caption=caption, label=label)
        parts.extend([r'\begingroup', r'\small',
                      r'\setlength{\tabcolsep}{3pt}',
                      r'\input{appendix/' + path.name + '}', r'\endgroup'])
    else:
        table.to_latex(path, index=False, escape=True,
                       float_format=lambda x: f'{x:.{decimals}f}')
        content = r'\input{appendix/' + path.name + '}'
        if wide:
            content = r'\resizebox{\linewidth}{!}{' + content + '}'
        parts.extend([r'\begin{table}[!htbp]', r'\centering',
                      r'\caption{' + caption + '}', r'\label{' + label + '}',
                      r'\small', r'\setlength{\tabcolsep}{4pt}', content,
                      r'\end{table}'])
    print('Saved:', path.name)


def setting_labels(table):
    table = table.copy()
    if 'train_size' in table:
        table['train_size'] = table['train_size'].map(lambda x: f'{int(x):,}')
    if 'validation_scheme' in table:
        table['validation_scheme'] = table['validation_scheme'].map(
            lambda x: 'Fixed 5k' if str(x) == 'fixed' else f'{int(x):,}')
    if 'validation_size' in table:
        table['validation_size'] = table['validation_size'].map(lambda x: f'{int(x):,}')
    if 'metric' in table:
        table['metric'] = table['metric'].map({'auc': 'AUC', 'brier': 'Brier'})
    return table.rename(columns={'train_size': 'Training', 'validation_scheme': 'Validation',
                                 'validation_size': 'Validation', 'metric': 'Metric'})

# %% A. Supplementary data analysis
section('Supplementary data analysis', 'app:data')
cohorts = {name: pd.read_csv(processed_dir / filename) for name, filename in
           [('Training', 'train.csv'), ('Validation', 'validation.csv'), ('Testing', 'test.csv')]}

numerical = {
    'loan_amnt': 'Requested loan amount (USD)',
    'annual_inc': 'Annual income (USD)',
    'fico_range_low': 'Lower bound of the FICO score range',
    'dti': 'Debt-to-income ratio',
    'delinq_2yrs': 'Delinquencies in the preceding two years',
    'inq_last_6mths': 'Credit inquiries in the preceding six months',
    'open_acc': 'Number of open credit accounts',
    'total_acc': 'Total number of credit accounts',
    'pub_rec': 'Number of derogatory public records',
    'revol_bal': 'Total revolving credit balance (USD)',
    'revol_util': 'Revolving credit utilization (percent)',
    'pub_rec_bankruptcies': 'Number of public-record bankruptcies',
    'tax_liens': 'Number of tax liens',
    'collections_12_mths_ex_med': 'Collections in prior 12 months, excluding medical',
    'credit_history_years': 'Years since earliest reported credit line'
}
categorical = {
    'emp_length': 'Employment length',
    'home_ownership': 'Home ownership status',
    'purpose': 'Purpose of the loan',
    'addr_state': 'US state of the borrower',
    'verification_status': 'Income verification status'
}
features = list(numerical) + list(categorical)

# A.1: replicate the raw-data cohort count from the data preparation notebook.
raw = pd.read_csv(project_dir / 'data' / 'raw' / 'Loan_status_2007-2020Q3.gzip',
                  compression=None, usecols=['issue_d', 'term', 'loan_status'], dtype=str)
raw = raw[raw['term'].str.contains('36', na=False)].copy()
raw['issue_date'] = pd.to_datetime(raw['issue_d'], format='%b-%Y', errors='coerce')
periods = {'Training': (date(2010,1,1), date(2013,3,31)),
           'Validation': (date(2013,4,1), date(2013,6,30)),
           'Testing': (date(2017,1,1), date(2017,3,31))}
rows = []
for name, df in cohorts.items():
    start, end = periods[name]
    sample = raw[raw['issue_date'].between(pd.Timestamp(start), pd.Timestamp(end))]
    resolved = sample['loan_status'].isin(['Fully Paid', 'Charged Off']).sum()
    rows.append({'Cohort': name, '36-month loans': len(sample),
                 'Resolved loans': resolved, 'Resolved (%)': 100 * resolved / len(sample),
                 'Observations': len(df), 'Default (%)': 100 * df['default'].mean()})
export_table(pd.DataFrame(rows), 'a1_cohorts',
             'Cohort characteristics before and after restricting the data to resolved loans.',
             'tab:app_cohorts', decimals=2, wide=True)

# A.2: predictor definitions.
rows = []
for kind, definitions in [('Numerical', numerical), ('Categorical', categorical)]:
    for predictor, description in definitions.items():
        rows.append({'Predictor': predictor, 'Description': description, 'Type': kind})
export_table(pd.DataFrame(rows), 'a2_predictors', 'Selected predictors and their definitions.',
             'tab:app_predictors', wide=True)

# A.3: one long table (all five statistics for each cohort).
rows = []
for name, df in cohorts.items():
    stats = df[list(numerical)].agg(['mean', 'std', 'median', 'min', 'max']).T
    stats.insert(0, 'Predictor', stats.index)
    stats.insert(0, 'Cohort', name)
    rows.append(stats.reset_index(drop=True))
table = pd.concat(rows, ignore_index=True).rename(columns={'mean': 'Mean', 'std': 'SD',
                 'median': 'Median', 'min': 'Min', 'max': 'Max'})
# Shorter name for the longest predictor, defined in A.2.
table['Predictor'] = table['Predictor'].replace({'collections_12_mths_ex_med': 'collections (12m)'})
export_table(table, 'a3_numerical',
             'Numerical descriptive statistics before imputation and standardization. Collections (12m) denotes collections excluding medical.',
             'tab:app_numerical', decimals=2, long=True)

# A.4: missing values before imputation.
missing = pd.DataFrame({'Predictor': features})
for name, df in cohorts.items():
    missing[name + ' (%)'] = (100 * df[features].isna().mean()).to_numpy()
export_table(missing, 'a4_missing', 'Percentage of missing values before imputation.',
             'tab:app_missing', decimals=2, wide=True)

# A.5: all categorical levels, including missing values.
rows = []
for predictor in categorical:
    distribution = pd.DataFrame({name: df[predictor].fillna('Missing').value_counts(normalize=True) * 100
                                 for name, df in cohorts.items()}).fillna(0).sort_index()
    distribution.insert(0, 'Category', distribution.index)
    distribution.insert(0, 'Predictor', predictor)
    rows.append(distribution.reset_index(drop=True))
export_table(pd.concat(rows, ignore_index=True), 'a5_categorical',
             'Categorical distributions within each cohort (percent). Missing values form a separate category.',
             'tab:app_categorical', decimals=2, long=True)

# %% B. Hyperparameter grids
section('Model configurations', 'app:implementation')
# Exact grid from 03_model_training.ipynb and epoch checkpoints in functions.py.
grid = pd.DataFrame([
    ('Logistic Regression', 'C', '0.00001, 0.0001, 0.001, 0.01, 0.1, 1, 10, 100'),
    ('Gradient Boosting', 'max_leaf_nodes', '7, 15, 31'),
    ('', 'learning_rate', '0.03, 0.07, 0.1'),
    ('', 'l2_regularization', '0, 1'),
    ('', 'min_samples_leaf', '20, 100'),
    ('MLP', 'hidden_layer_sizes', '(8,), (16,), (32,), (64,)'),
    ('', 'alpha', '0.1, 1, 10'),
    ('', 'learning_rate_init', '0.0003, 0.001'),
    ('', 'Epochs', '5, 10, 25, 50, 100')
], columns=['Model family', 'Hyperparameter', 'Values'])
export_table(grid, 'b1_grid', 'Hyperparameter grids (8 logistic regression, 36 boosting and 120 MLP candidates).',
             'tab:app_grid', wide=True)

# %% C. Supplementary selection results
section('Supplementary model-selection results', 'app:selection')
summary = pd.read_csv(evaluation_dir / 'summary_200.csv', dtype={'validation_scheme': str})
assert set(summary['repetitions']) == {200}
columns = ['train_size', 'validation_scheme', 'metric', 'mean_test_auc',
           'mean_test_brier', 'mean_configuration_regret']
selected = summary[columns].copy()
selected['mean_configuration_regret'] *= 1000
selected = setting_labels(selected).rename(columns={'mean_test_auc': 'Test AUC',
        'mean_test_brier': 'Test Brier', 'mean_configuration_regret': 'Config. regret x 1000'})
export_table(selected, 'c1_performance',
             'Mean testing performance and configuration regret across 200 repetitions. Regret is multiplied by 1,000.',
             'tab:app_performance', decimals=4, wide=True)

keys = ['train_size', 'validation_scheme', 'metric']
families = ['Logistic Regression', 'Gradient Boosting', 'MLP']
selected = pd.read_csv(evaluation_dir / 'selected_family_pct.csv', dtype={'validation_scheme': str})
best = pd.read_csv(evaluation_dir / 'test_best_family_pct.csv', dtype={'validation_scheme': str})
frequency = selected.merge(best, on=keys, suffixes=('_selected', '_best'), validate='one_to_one')
frequency = frequency[frequency['validation_scheme'] == '20000'].copy()
# Each cell: percentage selected / percentage best on test.
for family, short in zip(families, ['LR', 'GB', 'MLP']):
    frequency[short] = [f'{s:.1f} / {b:.1f}' for s, b in zip(frequency[family + '_selected'], frequency[family + '_best'])]
frequency = setting_labels(frequency[['train_size', 'metric', 'LR', 'GB', 'MLP']])
export_table(frequency, 'c2_frequencies',
             'Model-family frequencies with 20,000 validation loans. Each cell reports the percentage selected on validation / best among the three representatives on test. LR, GB and MLP denote logistic regression, gradient boosting and multilayer perceptron.',
             'tab:app_frequencies', wide=True)

# The comparison CSV uses percentage points for selection_error, raw units for regrets.
comparison = pd.read_csv(evaluation_dir / 'validation_size_comparison.csv')
rows = []
for (train_size, metric), group in comparison.groupby(['train_size', 'metric']):
    row = {'train_size': train_size, 'metric': metric}
    for measure, heading, scale in [('selection_error', 'Error (pp)', 1),
                                     ('family_regret', 'Family regret x 1000', 1000),
                                     ('configuration_regret', 'Config. regret x 1000', 1000)]:
        item = group[group['measure'] == measure].iloc[0]
        mean, low, high = (item[c] * scale for c in ['mean_change', 'mc_95_low', 'mc_95_high'])
        row[heading] = f'{mean:.2f} [{low:.2f}, {high:.2f}]'
    rows.append(row)
export_table(setting_labels(pd.DataFrame(rows)), 'c3_validation_comparison',
             'Paired mean changes and approximate 95\\% Monte Carlo intervals when increasing validation size from 1,000 to 20,000. Negative values indicate improvement. Intervals are conditional on the observed cohorts.',
             'tab:app_intervals', wide=True)

# %% D. Temporal robustness
section('Supplementary temporal robustness results', 'app:temporal')
temporal = pd.read_csv(evaluation_dir / 'temporal_summary.csv')
assert set(temporal['repetitions']) == {60}, 'Use the completed 60-repetition temporal experiment.'
keys = ['train_size', 'validation_size', 'metric']
holdout = temporal[temporal['evaluation_cohort'] == 'holdout'][keys + ['mean_auc', 'mean_brier']]
future = temporal[temporal['evaluation_cohort'] == 'future'][keys + ['mean_auc', 'mean_brier']]
table = holdout.merge(future, on=keys, suffixes=('_2013', '_2017'), validate='one_to_one')
table = table[keys + ['mean_auc_2013', 'mean_auc_2017', 'mean_brier_2013', 'mean_brier_2017']]
table = setting_labels(table).rename(columns={'mean_auc_2013': 'AUC 2013', 'mean_auc_2017': 'AUC 2017',
    'mean_brier_2013': 'Brier 2013', 'mean_brier_2017': 'Brier 2017'})
export_table(table, 'd1_temporal', 'Mean predictive performance of the same selected models in 2013 and 2017 across 60 repetitions.',
             'tab:app_temporal', decimals=4, wide=True)

# %% E. Financial analysis
section('Supplementary financial portfolio results', 'app:financial')
baseline = pd.read_csv(portfolio_dir / 'full_cohort_baseline.csv').iloc[0]
table = pd.DataFrame({'Measure': ['Number of loans', 'Funded amount (USD)', 'Cash surplus (USD)',
                                 'Capital-weighted default rate (%)', 'Cumulative cash return (%)'],
                      'Value': [f'{baseline["loans"]:,.0f}', f'{baseline["funded_usd"]:,.2f}',
                                f'{baseline["cash_surplus_usd"]:,.2f}', f'{baseline["default_pct"]:.3f}',
                                f'{baseline["cash_return_pct"]:.3f}']})
export_table(table, 'e1_baseline', 'Financial performance of the full testing cohort, without model-based screening.',
             'tab:app_baseline')

portfolio = pd.read_csv(portfolio_dir / 'portfolio_summary.csv', dtype={'validation_scheme': str})
assert set(portfolio['repetitions']) == {200}
keys = ['train_size', 'validation_scheme', 'metric']
measures = ['mean_return_regret_pp', 'mean_default_regret_pp', 'mean_pairwise_overlap_pct']
small = portfolio[portfolio['acceptance_rate'] == 0.20][keys + measures]
large = portfolio[portfolio['acceptance_rate'] == 0.50][keys + measures]
table = small.merge(large, on=keys, suffixes=('_20', '_50'), validate='one_to_one')
table = setting_labels(table).rename(columns={
    'mean_return_regret_pp_20': 'RR 20%', 'mean_default_regret_pp_20': 'DR 20%',
    'mean_pairwise_overlap_pct_20': 'O 20%', 'mean_return_regret_pp_50': 'RR 50%',
    'mean_default_regret_pp_50': 'DR 50%', 'mean_pairwise_overlap_pct_50': 'O 50%'})
export_table(table, 'e2_regret_overlap',
             'Mean return regret (RR) and default regret (DR), in percentage points, and mean pairwise capital overlap (O), in percent, for both investment budgets.',
             'tab:app_financial_regret', decimals=3, wide=True)

# Pool all settings for a compact descriptive comparison, weighting each decision equally.
comparisons = pd.read_csv(portfolio_dir / 'portfolio_comparisons.csv')
table = comparisons.groupby(['metric', 'acceptance_rate', 'selection_error']).agg(
    Decisions=('draw', 'size'),
    Return=('selected_cash_return_pct', 'mean'),
    Default=('selected_default_pct', 'mean'),
    RR=('return_regret_pp', 'mean'),
    DR=('default_regret_pp', 'mean')).reset_index()
table['selection_error'] = table['selection_error'].map({0: 'Correct', 1: 'Incorrect'})
table['acceptance_rate'] = table['acceptance_rate'].map(lambda x: f'{100*x:.0f}%')
table = setting_labels(table).rename(columns={'acceptance_rate': 'Budget', 'selection_error': 'Selection',
    'Return': 'Return (%)', 'Default': 'Default (%)', 'RR': 'RR (pp)', 'DR': 'DR (pp)'})
export_table(table, 'e3_selection_errors',
             'Financial outcomes by whether the statistical family selection matches the testing-best family. Results pool all training sizes and validation schemes, weighting each decision equally. These are descriptive comparisons, not causal estimates.',
             'tab:app_financial_errors', decimals=3, wide=True)

# The main paper retains its own bibliography and end{document}.
parts.append(r'\clearpage')
(appendix_dir / 'appendix.tex').write_text('\n\n'.join(parts) + '\n', encoding='utf-8')
print('Appendix generated in:', appendix_dir)
