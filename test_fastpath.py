#!/usr/bin/env python3
"""
Test script for debugging DataMuse LLM Planner fast-path detection.
"""

import sys
sys.path.append('/home/ishita/Desktop/Honors/DataMuse')

from llm_planner import make_plan, debug_fastpath, _fastpath, _compact_schema
import json

# Sample schema with unemployment data
test_schema = {
    "rows": 1000,
    "cols": 5,
    "columns": [
        {"name": "country", "dtype": "string"},
        {"name": "year", "dtype": "int64"},
        {"name": "unemployment_rate", "dtype": "float64"},
        {"name": "gdp_per_capita", "dtype": "float64"},
        {"name": "population", "dtype": "int64"},
    ]
}

# Test questions
test_questions = [
    "highest unemployment rate",
    "country with highest unemployment rate", 
    "top 5 countries by unemployment rate",
    "average unemployment rate",
    "show me the top 10 countries with highest unemployment",
    "which country has the lowest GDP per capita",
    "bottom 3 countries by population",
]

def test_question(question: str):
    print(f"\n{'='*60}")
    print(f"Question: {question}")
    print(f"{'='*60}")
    
    compact = _compact_schema(test_schema)
    
    # Debug the fast-path logic
    debug_info = debug_fastpath(question, compact)
    print("\nDEBUG INFO:")
    for key, value in debug_info.items():
        print(f"  {key}: {value}")
    
    # Test the fast-path directly
    fp_result = _fastpath(question, compact, "data")
    print(f"\nFAST-PATH RESULT:")
    if fp_result:
        # Add SQL synthesis like the real make_plan function does
        if not fp_result.get("sql"):
            from llm_planner import _synthesize_sql, _normalize_plan
            fp_result["sql"] = _synthesize_sql(fp_result, "data", compact)
            fp_result = _normalize_plan(fp_result, "data")
        
        print(json.dumps(fp_result, indent=2))
        print(f"\n✅ Generated SQL: {fp_result.get('sql', 'None')}")
    else:
        print("  None - would fall back to LLM")
    
    print("-" * 60)

if __name__ == "__main__":
    print("DataMuse LLM Planner Fast-Path Test")
    print("=" * 60)
    
    for question in test_questions:
        test_question(question)
    
    # Interactive mode
    print("\nInteractive mode - enter your own questions (or 'quit' to exit):")
    while True:
        user_question = input("\n> ").strip()
        if user_question.lower() in ['quit', 'exit', 'q']:
            break
        if user_question:
            test_question(user_question)
