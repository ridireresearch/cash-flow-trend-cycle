import pandas as pd
import numpy as np

def load_and_preprocess_shiller(filepath='data/raw/ie_data.xls'):
    """
    Loads Shiller data, filters to 1871-2022, and converts to a quarterly series.
    Returns a dataframe with ['date', 'p', 'd', 'pd', 'e', 'pe'].
    """
    # Read the data, skipping the top explanatory rows
    df = pd.read_excel(filepath, sheet_name='Data', skiprows=7)
    
    # Filter valid rows (remove trailing notes)
    df = df.dropna(subset=['Date', 'P', 'D'])
    
    # Create year and month columns
    df['Year'] = df['Date'].astype(int)
    # The fractional part is the month, e.g., 1871.01 -> 1
    df['Month'] = np.round((df['Date'] - df['Year']) * 100).astype(int)
    
    # Filter to 1871 - 2022
    df = df[(df['Year'] >= 1871) & (df['Year'] <= 2022)]
    
    # Extract quarterly data: March, June, September, December
    quarterly_df = df[df['Month'].isin([3, 6, 9, 12])].copy()
    
    # Ensure sorted chronologically
    quarterly_df = quarterly_df.sort_values(by=['Year', 'Month'])
    
    # Compute log variables
    # The paper uses annual dividends, takes logs and subtracts log(4) to convert them to a quarterly series.
    # Shiller's D is already trailing 12-month.
    quarterly_df['P'] = pd.to_numeric(quarterly_df['P'], errors='coerce')
    quarterly_df['D'] = pd.to_numeric(quarterly_df['D'], errors='coerce')
    quarterly_df['E'] = pd.to_numeric(quarterly_df['E'], errors='coerce')
    quarterly_df = quarterly_df.dropna(subset=['P', 'D', 'E'])
    
    # log dividend (quarterly rate)
    quarterly_df['log_D'] = np.log(quarterly_df['D']) - np.log(4)
    # log earnings (quarterly rate)
    quarterly_df['log_E'] = np.log(quarterly_df['E']) - np.log(4)
    
    # log price
    quarterly_df['log_P'] = np.log(quarterly_df['P'])
    
    # log price-dividend ratio
    quarterly_df['pd'] = quarterly_df['log_P'] - quarterly_df['log_D']
    # log price-earnings ratio
    quarterly_df['pe'] = quarterly_df['log_P'] - quarterly_df['log_E']
    
    # rename for convenience
    quarterly_df['p'] = quarterly_df['log_P']
    quarterly_df['d'] = quarterly_df['log_D']
    quarterly_df['e'] = quarterly_df['log_E']
    quarterly_df['date'] = pd.to_datetime(quarterly_df['Year'].astype(str) + '-' + quarterly_df['Month'].astype(str) + '-01')
    
    return quarterly_df[['date', 'p', 'd', 'pd', 'e', 'pe', 'Year', 'Month']].copy()

if __name__ == "__main__":
    df = load_and_preprocess_shiller()
    print("Preprocessing successful. Shape:", df.shape)
    print(df.head())
