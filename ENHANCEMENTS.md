# DataMuse LLM Planner Enhancements

## Summary of Improvements Made

### 1. Enhanced Fast-Path Detection

**Expanded Keywords:**
- **EXTREME**: Added "best", "greatest" to MAX detection, "worst", "least" to MIN detection
- **AVERAGE**: Added "typical" to average detection  
- **TOP N**: Added comprehensive TOP N pattern detection

**New Fast-Path Categories:**
- **TOP N Detection**: Handles patterns like "top 5", "bottom 10", "first 3", "last 7"
- **Time-Based Aggregation**: Detects "monthly sales", "yearly growth", "quarterly revenue"
- **Grouping Detection**: Identifies grouping patterns like "by country", "per state", "each region"

### 2. Improved Column Matching

**Enhanced `_pick_metric_column()` with 5-tier priority system:**

1. **Exact column name match** in question
2. **Domain-specific hints** (expanded dictionary with 15+ domains)
3. **Partial word matching** (handles "employ" → "unemployment")
4. **Token overlap** between question and column names
5. **Fallback numeric indicators** for generic numeric questions

**Expanded Domain Hints:**
```python
"unemployment": ["unemployment_rate", "unemployment", "jobless", "unemp", "unemployed"],
"inflation": ["inflation_rate", "inflation", "cpi", "price_index"],
"gdp": ["gdp", "gross_domestic", "economic_output"],
"population": ["population", "pop", "people", "residents"],
# ... 11 more domain categories
```

### 3. New Helper Functions

**`_detect_topn(question)`**: 
- Uses regex to find patterns like "top 5", "bottom 10"
- Returns `(n, is_ascending)` tuple
- Validates reasonable bounds (1-100)

**`_detect_grouping_column(question, columns)`**:
- Finds grouping keywords: "by", "per", "each", "for each", "across"
- Matches to appropriate categorical columns
- Prefers non-numeric columns for grouping

**`_detect_time_aggregation(question, columns)`**:
- Detects time frequencies: daily, weekly, monthly, quarterly, yearly
- Finds date/datetime columns in schema
- Returns `(time_column, frequency)` for time-series analysis

### 4. Improved Query Plans

**TOP N with Grouping**:
```json
{
  "operation": "TOPN",
  "n": 5,
  "metric": {"op": "sum", "col": "revenue", "ascending": false},
  "group_by": ["country"],
  "chart": {"type": "bar", "encodings": {"x": "country", "y": "revenue"}}
}
```

**Time-Based Aggregation**:
```json
{
  "operation": "AGGREGATE", 
  "time_bucket": {"column": "date", "freq": "M"},
  "metrics": [{"op": "sum", "col": "sales", "as": "M_sales"}],
  "chart": {"type": "line", "encodings": {"x": "M_date", "y": "M_sales"}}
}
```

### 5. Better Error Handling

- **Duplicate removal** in column matching
- **Boundary validation** for TOP N queries
- **Graceful fallbacks** when column matching is ambiguous
- **Comprehensive notes** for transparency

## Test Cases Now Handled

✅ **"Highest unemployment rate"** → EXTREME plan with unemployment_rate column  
✅ **"Top 5 countries by GDP"** → TOP N with grouping  
✅ **"Average inflation"** → AGGREGATE with inflation_rate column  
✅ **"Monthly sales trends"** → Time-based aggregation with line chart  
✅ **"Bottom 3 performers"** → TOP N ascending with limit 3  

## Benefits

1. **Faster Response Times**: More queries bypass LLM calls
2. **More Accurate Results**: Better column matching reduces wrong answers
3. **Enhanced User Experience**: Proper chart type suggestions
4. **Cost Reduction**: Fewer API calls to Gemini
5. **Transparency**: Clear notes explaining plan derivation

## Backward Compatibility

All existing functionality is preserved. Changes are additive and fall back gracefully to the original Gemini LLM path when fast-paths don't match.
