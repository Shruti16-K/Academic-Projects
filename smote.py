import pandas as pd
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE

data = pd.read_csv('C:/Users/sheik/Downloads/HIV_dataset.csv')
df = data.apply(lambda col: LabelEncoder().fit_transform(col) if col.dtypes == 'object' else col)

# Separate features and target
X = df.drop('Result', axis=1)
y = df['Result']

# Apply SMOTE
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

# Save the resampled dataset
resampled_df = pd.DataFrame(X_resampled, columns=X.columns)
resampled_df['Result'] = y_resampled
resampled_df.to_csv('HIV_dataset_resampled2.csv', index=False)

print("SMOTE applied successfully! Balanced dataset saved as 'HIV_dataset_resampled2.csv'.")