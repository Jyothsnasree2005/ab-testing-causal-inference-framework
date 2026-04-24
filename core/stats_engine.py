import numpy as np
from scipy import stats
from scipy.stats import beta, fisher_exact, mannwhitneyu, ttest_ind
from statsmodels.stats.proportion import proportions_ztest, proportion_confint
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.multitest import multipletests
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors


def compute_sample_size(baseline, mde, alpha=0.05, power=0.80):
    if baseline <= 0 or mde <= 0:
        return 0
    effect_size = mde / baseline
    analysis = NormalIndPower()
    n = analysis.solve_power(effect_size=effect_size, alpha=alpha, power=power, ratio=1)
    return int(np.ceil(n))


def srm_check(n_a, n_b):
    observed = np.array([n_a, n_b])
    expected = np.array([(n_a+n_b)/2, (n_a+n_b)/2])
    _, p = stats.chisquare(observed, expected)
    return p


def frequentist_binary_test(data):
    A = data[data['variant'] == 'A']['converted']
    B = data[data['variant'] == 'B']['converted']
    count = np.array([A.sum(), B.sum()])
    nobs = np.array([len(A), len(B)])
    stat, p = proportions_ztest(count, nobs)
    cr_a = A.mean()
    cr_b = B.mean()
    lift = ((cr_b - cr_a) / cr_a * 100) if cr_a != 0 else 0
    ci_a = proportion_confint(A.sum(), len(A), alpha=0.05, method='wilson')
    ci_b = proportion_confint(B.sum(), len(B), alpha=0.05, method='wilson')
    return {'A': A, 'B': B, 'stat': stat, 'p_value': p, 'cr_A': cr_a, 'cr_B': cr_b, 'lift': lift, 'ci_A': ci_a, 'ci_B': ci_b, 'sample_A': len(A), 'sample_B': len(B)}


def fisher_test(A, B):
    table = [[A.sum(), len(A)-A.sum()], [B.sum(), len(B)-B.sum()]]
    _, p = fisher_exact(table)
    return p


def multiple_testing_correction(p_values):
    bonf = multipletests(p_values, method='bonferroni')[1]
    fdr = multipletests(p_values, method='fdr_bh')[1]
    return bonf, fdr


def bayesian_ab(A, B, samples=20000):
    alpha_A = 1 + A.sum()
    beta_A = 1 + len(A) - A.sum()
    alpha_B = 1 + B.sum()
    beta_B = 1 + len(B) - B.sum()
    samples_A = beta.rvs(alpha_A, beta_A, size=samples)
    samples_B = beta.rvs(alpha_B, beta_B, size=samples)
    prob_B_better = float(np.mean(samples_B > samples_A))
    expected_loss = float(np.mean(np.maximum(samples_A - samples_B, 0)))
    ci_A = np.percentile(samples_A, [2.5, 97.5])
    ci_B = np.percentile(samples_B, [2.5, 97.5])
    return prob_B_better, expected_loss, samples_A, samples_B, ci_A, ci_B


def apply_cuped(data):
    if 'pre_metric' not in data.columns or data['pre_metric'].var() == 0:
        return None
    theta = np.cov(data['converted'], data['pre_metric'])[0, 1] / np.var(data['pre_metric'])
    adjusted = data['converted'] - theta * (data['pre_metric'] - data['pre_metric'].mean())
    original_var = data['converted'].var()
    adjusted_var = adjusted.var()
    if original_var == 0:
        return None
    reduction = (1 - adjusted_var / original_var) * 100
    adjusted_data = data.copy()
    adjusted_data['cuped_adjusted'] = adjusted
    return adjusted_data, reduction


def continuous_metric_tests(data):
    if 'revenue' not in data.columns or 'variant' not in data.columns:
        return None
    rev_A = data[data['variant'] == 'A']['revenue']
    rev_B = data[data['variant'] == 'B']['revenue']
    _, t_p = ttest_ind(rev_A, rev_B, equal_var=False)
    _, mw_p = mannwhitneyu(rev_A, rev_B, alternative='two-sided')
    return t_p, mw_p


def run_did(data):
    before_control = data[(data['group']=='control') & (data['period']=='before')]['converted'].mean()
    after_control = data[(data['group']=='control') & (data['period']=='after')]['converted'].mean()
    before_treat = data[(data['group']=='treatment') & (data['period']=='before')]['converted'].mean()
    after_treat = data[(data['group']=='treatment') & (data['period']=='after')]['converted'].mean()
    return (after_treat - before_treat) - (after_control - before_control)


def propensity_score_matching(data):
    if not all(col in data.columns for col in ['treated','converted']):
        return None
    covariates = [col for col in data.columns if col.startswith('cov_')]
    if not covariates:
        return None
    X = data[covariates]
    y = data['treated']
    if y.nunique() < 2:
        return None
    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)
    scored = data.copy()
    scored['propensity_score'] = model.predict_proba(X)[:, 1]
    treated = scored[scored['treated'] == 1]
    control = scored[scored['treated'] == 0]
    if len(treated) == 0 or len(control) == 0:
        return None
    nn = NearestNeighbors(n_neighbors=1)
    nn.fit(control[['propensity_score']])
    _, indices = nn.kneighbors(treated[['propensity_score']])
    matched_control = control.iloc[indices.flatten()]
    return treated['converted'].mean() - matched_control['converted'].mean()


def decision_engine(p, prob, srm_p, lift):
    if srm_p < 0.05:
        return 'Investigate', 'Sample Ratio Mismatch detected.'
    if p < 0.05 and prob > 0.95 and lift > 0:
        return 'Ship', 'Strong frequentist and Bayesian evidence.'
    if p < 0.1 or prob > 0.8:
        return 'Continue / Hold', 'Promising but not conclusive.'
    return 'Do Not Ship', 'Insufficient evidence.'
