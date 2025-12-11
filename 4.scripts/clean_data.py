import pandas as pd
import os

def main():
    # Configuration
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_file = os.path.join(script_dir, "18mois.csv")
    output_file = os.path.join(script_dir, "onduleur1_2.csv")

    print(f"Loading data from {input_file}...")
    
    if not os.path.exists(input_file):
        print(f"Error: Input file not found at {input_file}")
        return

    try:
        # Load the dataset
        # Using semicolon delimiter as established in previous steps
        df = pd.read_csv(input_file, sep=';', encoding='utf-8', engine='python')
        
        # Filter columns
        print("Filtering columns...")
        cols_to_keep = []
        for col in df.columns:
            col_upper = col.upper()
            if "DATE" in col_upper or "TIME" in col_upper or "ONDULEUR_1" in col_upper or "ONDULEUR_2" in col_upper:
                cols_to_keep.append(col)
        
        filtered_df = df[cols_to_keep]
        
        # Verification
        print("\n--- Kept Columns ---")
        for col in cols_to_keep:
            print(f"- {col}")
            
        print("\n--- First 3 Rows ---")
        print(filtered_df.head(3))
        
        # Save the cleaned dataset
        print(f"\nSaving cleaned data to {output_file}...")
        filtered_df.to_csv(output_file, index=False, sep=';')
        print("Done.")
        
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
