import pandas as pd
from sklearn.model_selection import train_test_split

# Load raw data (Python handles forward slashes perfectly on Windows)
df = pd.read_csv('data/raw/winequality-red.csv', sep=';')

# Binarize the target: 1 if quality > 5 else 0
df['quality'] = (df['quality'] > 5).astype(int)

# Split the data
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['quality'])

# Save to CSV
train_df.to_csv('data/train.csv', index=False)
test_df.to_csv('data/test.csv', index=False)