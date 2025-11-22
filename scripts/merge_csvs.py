import os
import re
import pandas as pd
from datetime import datetime

def main():
    # Configuration
    # Use absolute path for safety, based on the script's location
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, "data")
    output_file = os.path.join(script_dir, "18mois.csv")
    
    start_date = datetime(2023, 12, 1)
    end_date = datetime(2025, 5, 31)
    
    # Regex to extract the first date (YYYY-MM-DD) from filename
    date_pattern = re.compile(r"^(\d{4}-\d{2}-\d{2})")
    
    files_to_process = []
    
    print(f"Scanning '{data_dir}' for CSV files...")
    
    if not os.path.exists(data_dir):
        print(f"Error: Data directory not found at {data_dir}")
        return

    # 1. Traverse directory
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if file.lower().endswith(".csv"):
                match = date_pattern.search(file)
                if match:
                    date_str = match.group(1)
                    try:
                        file_date = datetime.strptime(date_str, "%Y-%m-%d")
                        
                        # 2. Filter by date range
                        if start_date <= file_date <= end_date:
                            full_path = os.path.join(root, file)
                            files_to_process.append((file_date, full_path))
                    except ValueError:
                        print(f"Skipping file with invalid date format: {file}")
                        continue

    # 3. Sort chronologically
    files_to_process.sort(key=lambda x: x[0])
    
    if not files_to_process:
        print("No files found matching the criteria.")
        return

    print(f"Found {len(files_to_process)} files to merge.")
    
    # 4. Read and Concatenate
    dfs = []
    for date_obj, file_path in files_to_process:
        try:
            # Input files use semicolon delimiter
            df = pd.read_csv(file_path, sep=';', encoding='utf-8', engine='python')
            dfs.append(df)
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            
    if not dfs:
        print("No dataframes created.")
        return

    print("Concatenating data...")
    final_df = pd.concat(dfs, ignore_index=True)
    
    # 5. Export
    print(f"Exporting to {output_file}...")
    # Output using semicolon separator for Excel compatibility in user's region
    final_df.to_csv(output_file, index=False, sep=';')
    print("Done.")

if __name__ == "__main__":
    main()
