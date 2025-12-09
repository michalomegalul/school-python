import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def load_data(lifestyle_path: str, names_path: str) -> tuple:
    """
    Loads the datasets from CSV files.

    lifestyle_path: str - path to student_lifestyle_dataset.csv
    names_path: str - path to us_dataset_real_names.csv
    Returns: tuple of two DataFrames (lifestyle_df, names_df)
    """
    df_lifestyle = pd.read_csv(lifestyle_path)
    df_names = pd.read_csv(names_path)
    return df_lifestyle, df_names

def clean_lifestyle_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans the lifestyle data.

    df: pd.DataFrame - raw lifestyle dataframe
    Returns: pd.DataFrame - cleaned dataframe
    """
    # Create a copy
    df = df.copy()

    # Trim whitespace for string columns
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].astype(str).str.strip()
        df[col].replace({'': np.nan, 'nan': np.nan}, inplace=True)

    # A) Drop duplicates
    df.drop_duplicates(inplace=True)

    # E) Convert numeric columns
    hour_cols = [
        'Study_Hours_Per_Day', 'Extracurricular_Hours_Per_Day',
        'Sleep_Hours_Per_Day', 'Social_Hours_Per_Day',
        'Physical_Activity_Hours_Per_Day'
    ]

    for col in hour_cols + ['GPA']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Normalize stress text (Low/Moderate/High)
    df['Stress_Level'] = df['Stress_Level'].str.lower().replace({
        'medium': 'moderate',
        'moedrate': 'moderate' # handling potential typos
    })

    # C) & D) Handle GPA outliers (0.0 - 4.0)
    # Replace invalid GPAs with mean
    valid_gpa_mask = (df['GPA'] >= 0.0) & (df['GPA'] <= 4.0)
    mean_gpa = df.loc[valid_gpa_mask, 'GPA'].mean()

    # Fill NaN and fix outliers
    df.loc[~valid_gpa_mask, 'GPA'] = np.nan
    df['GPA'].fillna(mean_gpa, inplace=True)

    # C) & D) Handle Hour columns (0 - 24)
    # First, mark invalid values as NaN
    for col in hour_cols:
        invalid_mask = (df[col] < 0) | (df[col] > 24)
        df.loc[invalid_mask, col] = np.nan

    # Fill NaNs using 24 - sum(others)
    def fill_hours(row):
        values = row[hour_cols]
        for c in hour_cols:
            if pd.isna(values[c]):
                # Sum other valid hour columns
                others_sum = values.drop(c).sum(skipna=True)
                # Calculate remaining time, ensuring it's not negative
                fill_val = max(24.0 - others_sum, 0.0)
                row[c] = fill_val
        return row

    df = df.apply(fill_hours, axis=1)

    return df

def clean_names_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans the names data, handles age outliers and types.

    df: pd.DataFrame - the raw names dataframe
    Returns: pd.DataFrame - the cleaned dataframe
    """
    df = df.copy()

    # Trim strings
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].astype(str).str.strip()
        df[col].replace({'': np.nan, 'nan': np.nan}, inplace=True)

    # A) Drop duplicates
    df.drop_duplicates(inplace=True)

    # E) Convert age to numeric
    df['age'] = pd.to_numeric(df['age'], errors='coerce')

    # C) & D) Handle Age outliers (15 - 100)
    valid_age_mask = (df['age'] >= 15) & (df['age'] <= 100)
    mean_age = df.loc[valid_age_mask, 'age'].mean()

    # If mean_age is nan (no valid ages)
    if pd.isna(mean_age):
        mean_age = 20.0

    # Replace invalid and NaN with mean
    df.loc[~valid_age_mask, 'age'] = np.nan
    df['age'].fillna(mean_age, inplace=True)

    return df

def merge_datasets(df_names: pd.DataFrame, df_lifestyle: pd.DataFrame) -> pd.DataFrame:
    """
    Merges the two datasets on student ID.

    df_names: pd.DataFrame - cleaned names data
    df_lifestyle: pd.DataFrame - cleaned lifestyle data
    Returns: pd.DataFrame - merged dataframe
    """
    # Ensure IDs are strings for merging
    df_names['id'] = df_names['id'].astype(str).str.strip()
    df_lifestyle['Student_ID'] = df_lifestyle['Student_ID'].astype(str).str.strip()

    # Inner join
    df_merged = pd.merge(df_names, df_lifestyle, left_on='id', right_on='Student_ID', how='inner')

    return df_merged

def generate_plots(df: pd.DataFrame) -> None:
    """
    Generates and saves histograms and heatmaps as JPG files.

    df: pd.DataFrame - the merged dataframe containing data for plotting
    """
    # Set style
    sns.set_theme(style="dark")

    # 1. Histogram of GPA
    plt.figure(figsize=(10, 6))
    sns.histplot(df['GPA'], kde=True, bins=20, color='orangered')
    plt.title('Distribution of GPA')
    plt.xlabel('GPA')
    plt.ylabel('Count')
    plt.savefig('gpa_histogram.jpg')
    plt.close()

    # Prepare data for correlation: Map stress to numbers
    # low -> 1, moderate -> 2, high -> 3
    stress_mapping = {'low': 1, 'moderate': 2, 'high': 3}
    df['stress_numeric'] = df['Stress_Level'].map(stress_mapping)

    # 2. Heatmap: Sleep vs Stress
    plt.figure(figsize=(8, 6))
    # We select just the two columns to correlate
    corr_data = df[['Sleep_Hours_Per_Day', 'stress_numeric']].corr()
    sns.heatmap(corr_data, annot=True, cmap='inferno', vmin=-1, vmax=1)
    plt.title('Correlation: Sleep Hours vs Stress Level')
    plt.savefig('sleep_stress_heatmap.jpg')
    plt.close()

    # 3. Heatmap: Social Activities vs Stress
    plt.figure(figsize=(8, 6))
    corr_data_social = df[['Social_Hours_Per_Day', 'stress_numeric']].corr()
    sns.heatmap(corr_data_social, annot=True, cmap='inferno', vmin=-1, vmax=1)
    plt.title('Correlation: Social Hours vs Stress Level')
    plt.savefig('social_stress_heatmap.jpg')
    plt.close()

def compute_and_print_stats(df: pd.DataFrame) -> None:
    """
    Computes statistics and prints a summary.

    df: pd.DataFrame - the merged dataframe
    """
    # a) Age of youngest and oldest
    min_age = df['age'].min()
    max_age = df['age'].max()

    # b) Average GPA by city
    gpa_by_city = df.groupby('city')['GPA'].mean()

    # 5) Short summary
    summary_text = (
        "\n--- SHRNUTÍ ---\n"
        "Na základě dat jsme zjistil, že věkové rozpětí studentů "
        f"se pohybuje od {min_age:.0f} do {max_age:.0f} let. \n"
    )
    # Save summary to file
    with open('analysis_summary.txt', 'w', encoding='utf-8') as f:
        f.write(summary_text)

def main():
    # File paths
    lifestyle_file = 'student_lifestyle_dataset.csv'
    names_file = 'us_dataset_real_names.csv'

    # 1. Load
    df_life, df_names = load_data(lifestyle_file, names_file)

    # 2. Clean
    df_life_clean = clean_lifestyle_data(df_life)
    df_names_clean = clean_names_data(df_names)

    # 3. Merge
    df_merged = merge_datasets(df_names_clean, df_life_clean)

    # 4. Stats & Plots
    generate_plots(df_merged)
    compute_and_print_stats(df_merged)


if __name__ == "__main__":
    main()
