import pandas as pd
import os

def main():
    # Configuration
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_file = os.path.join(script_dir, "onduleur1_2.csv")
    output_file = os.path.join(script_dir, "features_list.txt")

    print(f"Loading data from {input_file}...")
    
    if not os.path.exists(input_file):
        print(f"Error: Input file not found at {input_file}")
        return

    try:
        # Load the dataset
        df = pd.read_csv(input_file, sep=';', encoding='utf-8', engine='python')
        columns = df.columns.tolist()
        
        # Separate columns
        common_cols = []
        ond1_cols = []
        ond2_cols = []
        other_cols = []

        for col in columns:
            col_upper = col.upper()
            if "ONDULEUR_1" in col_upper:
                ond1_cols.append(col)
            elif "ONDULEUR_2" in col_upper:
                ond2_cols.append(col)
            elif "DATE" in col_upper or "TIME" in col_upper:
                common_cols.append(col)
            else:
                other_cols.append(col)

        # Write to file
        print(f"Writing features to {output_file}...")
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("--- COMMON COLUMNS ---\n")
            for col in common_cols:
                f.write(f"{col}\n")
            
            f.write("\n--- ONDULEUR 1 COLUMNS ---\n")
            for col in ond1_cols:
                f.write(f"{col}\n")
                
            f.write("\n--- ONDULEUR 2 COLUMNS ---\n")
            for col in ond2_cols:
                f.write(f"{col}\n")
                
            if other_cols:
                f.write("\n--- OTHER COLUMNS ---\n")
                for col in other_cols:
                    f.write(f"{col}\n")

        # Display first 20 and last 20 columns
        print("\n--- First 20 Columns ---")
        for col in columns[:20]:
            print(col)
            
        print("\n--- Last 20 Columns ---")
        for col in columns[-20:]:
            print(col)
            
        print("\nDone.")

    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
