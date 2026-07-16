import numpy as np
import pandas as pd

INPUT_PATH = r"C:\Users\user\Desktop\FDP\Titanic_Dataset\Titanic-Dataset.csv"
OUTPUT_PATH = r"C:\Users\user\Desktop\FDP\Titanic_Dataset\Titanic-Dataset-cleaned.csv"


def clean_titanic_dataset(path: str) -> pd.DataFrame:
    """Load the Titanic CSV and clean it for model training."""
    df = pd.read_csv(path)

    # Convert numeric columns and keep the original dataset as a copy
    for col in ['PassengerId', 'Survived', 'Pclass', 'Age', 'SibSp', 'Parch', 'Fare']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Remove exact duplicate rows
    df = df.drop_duplicates()

    # Fix invalid values before imputation
    df.loc[df['Age'] < 0, 'Age'] = np.nan
    df.loc[df['Fare'] < 0, 'Fare'] = np.nan

    # Fill missing numeric values with medians
    df['Age'] = df['Age'].fillna(df['Age'].median())
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())

    # Fill categorical missing values with the most common value
    embarked_mode = df['Embarked'].mode(dropna=True)
    if not embarked_mode.empty:
        df['Embarked'] = df['Embarked'].fillna(embarked_mode.iloc[0])

    # Replace missing Cabin values with a placeholder
    df['Cabin'] = df['Cabin'].fillna('Unknown')

    # Encode simple categorical columns for model use
    df['Sex'] = df['Sex'].astype(str).str.strip().str.lower().map({'male': 0, 'female': 1}).fillna(2)
    df['Embarked'] = df['Embarked'].astype(str).str.strip().str.upper().map({'C': 0, 'Q': 1, 'S': 2}).fillna(3)

    return df


def main() -> None:
    raw_df = pd.read_csv(INPUT_PATH)
    print('Original missing values:')
    print(raw_df.isnull().sum())

    cleaned_df = clean_titanic_dataset(INPUT_PATH)
    print('\nMissing values after cleaning:')
    print(cleaned_df.isnull().sum())

    print('\nCleaned dataset preview:')
    print(cleaned_df.head())

    cleaned_df.to_csv(OUTPUT_PATH, index=False)
    print(f'\nSaved cleaned dataset to: {OUTPUT_PATH}')


if __name__ == '__main__':
    main()
