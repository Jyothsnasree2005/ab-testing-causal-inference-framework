import numpy as np
import pandas as pd
np.random.seed(42)
n = 6000
data = pd.DataFrame({
    'user_id': range(n),
    'group': np.random.choice(['control','treatment'], size=n),
    'period': np.random.choice(['before','after'], size=n),
    'day': np.random.randint(1, 15, size=n),
})
data['converted'] = 0
for i in range(n):
    if data.loc[i, 'group'] == 'control':
        p = 0.10 if data.loc[i, 'period'] == 'before' else 0.11
    else:
        p = 0.10 if data.loc[i, 'period'] == 'before' else 0.14
    data.loc[i, 'converted'] = np.random.binomial(1, p)
data.to_csv('did_data.csv', index=False)
print('Generated did_data.csv')
