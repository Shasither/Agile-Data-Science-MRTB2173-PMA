import pandas as pd
import sys

def run_validation():
    print("--- Starting Automated Data Validation Pipeline ---")
    try:
        # Load dataset
        df = pd.read_excel("CellPhoneSurvey.xlsx")
        
        # 1. Check Missing Values in Price
        missing_price = df['Price'].isnull().sum()
        if missing_price > 0:
            print(f"[FAIL] Data Quality Alert: Found {missing_price} missing values in 'Price'.")
            sys.exit(1) # Return non-zero code to fail CI/CD build
        else:
            print("[PASS] Missing Value Check: No missing values in 'Price'.")

        # 2. Check Duplicate Records
        duplicate_count = df.duplicated().sum()
        if duplicate_count > 0:
            print(f"[FAIL] Data Quality Alert: Found {duplicate_count} duplicate rows.")
            sys.exit(1)
        else:
            print("[PASS] Duplicate Record Check: No duplicate entries found.")
            
        print("--- All Data Quality Checks Passed Successfully! ---")
        sys.exit(0)
        
    except Exception as e:
        print(f"[ERROR] Pipeline execution crashed: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    run_validation()
