import os
import pandas as pd

def test_dataset_exists():
    """Test if the target excel dataset is present in the workspace."""
    assert os.path.exists("CellPhoneSurvey.xlsx"), "Missing critical file: CellPhoneSurvey.xlsx!"
    print("[TEST PASSED]: CellPhoneSurvey.xlsx dataset is present.")

def test_validation_script_exists():
    """Test if the automated validation script is present."""
    assert os.path.exists("validate_data.py"), "Missing critical script: validate_data.py!"
    print("[TEST PASSED]: validate_data.py script is present.")

def test_dataset_structure():
    """Test if the dataset contains the expected minimum variables for modeling."""
    df = pd.read_excel("CellPhoneSurvey.xlsx")
    expected_columns = ["Price", "Monthly plan price", "Total $'s spent"]
    for col in expected_columns:
        assert col in df.columns, f"Data structure mismatch! Missing expected column: {col}"
    print("[TEST PASSED]: Dataset contains all primary features for regression.")

if __name__ == "__main__":
    print("--- Executing Automated Unit Tests ---")
    test_dataset_exists()
    test_validation_script_exists()
    test_dataset_structure()
    print("--- All Continuous Integration Tests Passed! ---")
