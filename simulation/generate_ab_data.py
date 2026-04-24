import numpy as np
import pandas as pd
np.random.seed(42)
n = 8000
data = pd.DataFrame({
    'user_id': range(n),
    'variant': np.random.choice(['A','B'], size=n),
    'day': np.random.randint(1, 15, size=n),
    'device': np.random.choice(['mobile','desktop'], size=n),
    'country': np.random.choice(['India','US','UK'], size=n),
    'user_tenure': np.random.choice(['new','returning'], size=n),
    'pre_metric': np.random.normal(0.10, 0.03, size=n),
    'revenue': np.random.gamma(2, 20, size=n)
})
base = 0.10
lift = 0.02
probs = np.where(data['variant'] == 'B', base + lift, base)
data['converted'] = np.random.binomial(1, probs)
data.to_csv('ab_data.csv', index=False)
print('Generated ab_data.csv')
