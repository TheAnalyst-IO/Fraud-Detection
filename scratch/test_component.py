import sys
import json
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.prediction import predict_single_transaction, get_model_display_name

def test_render():
    from app import render_console_and_result_component
    
    # 1. Standby
    html1 = render_console_and_result_component(None, "random_forest")
    assert "FRAUD DETECTION ENGINE" in html1
    assert "STANDBY" in html1
    assert "Awaiting Transaction Analysis" in html1
    print("Standby test passed!")

    # 2. Failed
    html2 = render_console_and_result_component({"is_failed": True, "error": "Bad amount"}, "random_forest")
    assert "FAILED" in html2
    assert "Bad amount" in html2
    print("Failed test passed!")

    # 3. Active
    pred = predict_single_transaction(10, "PAYMENT", 120.0, "random_forest")
    html3 = render_console_and_result_component({"id": "sub_123", "result": pred, "is_failed": False}, "random_forest")
    assert "FRAUD DETECTION ENGINE" in html3
    assert "ANALYZING..." in html3
    assert "LIKELY LEGITIMATE" in html3
    assert "Skip Animation" in html3
    print("Active test passed!")

if __name__ == "__main__":
    test_render()
    print("All component tests passed!")
