# 🎵 DataMuse

**DataMuse** is an intelligent data analysis tool that converts natural language questions into SQL queries and visualizations. It combines deterministic fast-path detection with AI-powered query planning to provide accurate, fast responses to your data questions.

## 🌟 Features

### 🚀 **Fast-Path Detection**
- **Instant responses** for common queries without AI calls
- **Smart column matching** using domain-specific hints
- **Pattern recognition** for highest/lowest, averages, top N, and time-series queries

### 🤖 **AI-Powered Fallback**
- **Gemini integration** for complex queries
- **SQL repair** functionality for error correction
- **Structured query plans** with proper schema validation

### 📊 **Dual Execution Engines**
- **DuckDB**: High-performance SQL execution for large datasets
- **Pandas**: Fallback engine for complex data manipulations

### 📈 **Smart Visualizations**
- **Auto-chart selection** based on query type
- **Interactive plots** using Plotly
- **Table views** for detailed data inspection

## 🏗️ Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Streamlit     │    │   LLM Planner    │    │  Execution      │
│   Frontend      │───▶│   (llm_planner)  │───▶│  Engines        │
│   (app.py)      │    │                  │    │                 │
└─────────────────┘    └──────────────────┘    └─────────────────┘
         │                       │                       │
         │              ┌────────▼────────┐             │
         │              │  Fast Paths:    │             │
         │              │  • EXTREME      │             │
         │              │  • AGGREGATE    │             │
         │              │  • TOP N        │             │
         │              │  • TIME_BUCKET  │             │
         │              └─────────────────┘             │
         │                       │                       │
         │              ┌────────▼────────┐             │
         │              │  Gemini LLM     │             │
         │              │  (Fallback)     │             │
         │              └─────────────────┘             │
         │                                               │
         ▼                                               ▼
┌─────────────────┐                            ┌─────────────────┐
│  Visualization  │                            │  DuckDB / Pandas│
│  (viz.py)       │◀───────────────────────────│  (engines)      │
└─────────────────┘                            └─────────────────┘
```

## 📁 Project Structure

```
DataMuse/
├── app.py              # Streamlit frontend application
├── llm_planner.py      # Core NL→SQL conversion with fast-paths
├── engine_duckdb.py    # DuckDB execution engine
├── engine_pandas.py    # Pandas fallback engine
├── viz.py              # Visualization and chart generation
├── guards.py           # Query validation and safety checks
├── utils.py            # Utility functions and caching
├── data_loader.py      # File upload and data loading
├── requirements.txt    # Python dependencies
├── test_fastpath.py    # Testing script for fast-path detection
└── ENHANCEMENTS.md     # Detailed enhancement documentation
```

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- Gemini API key (for complex queries)

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd DataMuse
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up Gemini API** (optional, for complex queries)
   ```bash
   export GEMINI_API_KEY="your-api-key-here"
   # or add to Streamlit secrets
   ```

4. **Run the application**
   ```bash
   streamlit run app.py
   ```

## 💡 Usage Examples

### ✅ **Fast-Path Queries** (No AI required)

```sql
-- Natural Language → Generated SQL + Automatic Graphs

"highest unemployment rate"
→ SELECT * FROM data ORDER BY unemployment_rate DESC LIMIT 1
📊 Chart: Table view of the single highest record

"top 5 countries by GDP"  
→ SELECT * FROM data ORDER BY gdp DESC LIMIT 5
📊 Chart: Bar chart with countries on X-axis, GDP on Y-axis

"average inflation rate"
→ SELECT AVG(inflation_rate) AS avg_inflation_rate FROM data
📊 Chart: Single value display with summary statistics

"monthly sales trends"
→ SELECT DATE_TRUNC('month', date) as month, SUM(sales) 
  FROM data GROUP BY month ORDER BY month
📊 Chart: Line chart showing sales trends over time

"top 10 products by revenue"
→ SELECT product, SUM(revenue) FROM data GROUP BY product 
  ORDER BY SUM(revenue) DESC LIMIT 10
📊 Chart: Horizontal bar chart for easy product comparison
```

### 🤖 **AI-Powered Queries** (Gemini fallback)

```sql
"Which countries had declining GDP but rising employment in 2023?"
📊 Chart: Scatter plot (GDP change vs Employment change) + Data table

"Show me the correlation between education spending and literacy rates"
📊 Chart: Scatter plot with correlation coefficient display

"What are the outliers in population density by continent?"
📊 Chart: Box plot + Highlighted outlier table

"Compare revenue trends across different product categories"
📊 Chart: Multi-line chart with category breakdowns
```

## 🎨 **Graph Generation Features**

### 📊 **Automatic Chart Selection Logic**

| Query Type | Natural Language Example | Generated Chart | Why This Chart? |
|------------|--------------------------|-----------------|------------------|
| **Single Record** | "highest unemployment rate" | 📋 **Table View** | Best for detailed record inspection |
| **Top N Comparison** | "top 10 countries by GDP" | 📊 **Bar Chart** | Perfect for ranking comparisons |
| **Time Series** | "monthly sales trends" | 📈 **Line Chart** | Shows trends over time clearly |
| **Two Metrics** | "GDP vs unemployment rate" | 🔵 **Scatter Plot** | Reveals correlations |
| **Summary Stats** | "average inflation rate" | 💯 **KPI Display** | Highlights key numbers |
| **Category Breakdown** | "sales by region" | 🥧 **Pie/Bar Chart** | Shows proportional data |

### 🎯 **Smart Encoding Detection**

DataMuse automatically determines:
- **X-axis**: Category columns, time columns, or independent variables
- **Y-axis**: Numeric metrics, calculated aggregations
- **Colors**: Grouping variables for multi-series data
- **Size**: Additional numeric dimensions for bubble charts

## 🎯 Supported Query Types

### 🔥 **Fast-Path Patterns**

| Pattern | Example | Generated Operation |
|---------|---------|-------------------|
| **Extreme Values** | "highest GDP", "lowest population" | `EXTREME` |
| **Averages** | "average income", "mean temperature" | `AGGREGATE` |
| **Top N** | "top 10 cities", "bottom 5 countries" | `TOPN` |
| **Time Series** | "monthly revenue", "yearly growth" | `TIME_BUCKET` |

### 🧠 **AI Patterns**
- Complex filtering and joins
- Statistical analysis
- Trend analysis
- Comparative queries
- Outlier detection

## 🔧 Configuration

### **Environment Variables**
```bash
GEMINI_API_KEY=your-gemini-api-key     # Required for AI features
GEMINI_MODEL=gemini-1.5-pro            # Optional: model selection
```

### **Streamlit Configuration**
Create `.streamlit/secrets.toml`:
```toml
GEMINI_API_KEY = "your-api-key"
```

## 📊 Data Sources

### **Supported Formats**
- **CSV files** (.csv)
- **Excel files** (.xlsx, .xls)
- **Pandas DataFrames** (programmatic use)

### **Column Type Detection**
- Automatic schema inference
- Numeric type recognition
- Date/time parsing
- Categorical data handling

## 🎨 Visualization Types

| Chart Type | Use Case | Auto-Selected When | Example Query |
|------------|----------|-------------------|---------------|
| **Table** | Detailed data view | Default for most queries | "show me all data" |
| **Bar Chart** | Comparisons, Top N | Grouping with metrics | "top 5 countries by GDP" |
| **Line Chart** | Time series, trends | Time-based aggregation | "monthly revenue trends" |
| **Scatter Plot** | Correlations | Two numeric columns | "GDP vs literacy rate" |
| **KPI Cards** | Summary statistics | Single metric queries | "average unemployment rate" |
| **Pie Chart** | Proportional data | Category percentages | "market share by region" |

### 🎨 **Interactive Features**
- **Hover tooltips** with detailed information
- **Zoom and pan** for large datasets
- **Click filtering** to drill down into data
- **Export options** (PNG, SVG, PDF)
- **Responsive design** for mobile and desktop

## 🛡️ Safety Features

### **Query Guards**
- **Row limits** to prevent memory issues
- **Column validation** against schema
- **SQL injection protection**
- **Timeout handling** for long queries

### **Error Handling**
- **Automatic repair** for broken SQL
- **Graceful fallbacks** between engines
- **User-friendly error messages**

## 🧪 Testing

Run the fast-path detection test:
```bash
python test_fastpath.py
```

Interactive testing:
```bash
echo "your question here" | python test_fastpath.py
```

## 🔍 Troubleshooting

### **Common Issues**

1. **"No fast-path detected"**
   - Try rephrasing with keywords: highest, lowest, average, top N
   - Check if column names match your question terms

2. **"Gemini API error"**
   - Verify `GEMINI_API_KEY` is set correctly
   - Check API quota and permissions

3. **"SQL execution failed"**
   - Verify data types match query expectations
   - Check for null values or data format issues

### **Debug Mode**

Enable detailed logging by adding to your query:
```python
from llm_planner import debug_fastpath

debug_info = debug_fastpath("your question", schema)
print(debug_info)
```

## 🤝 Contributing

1. **Fork the repository**
2. **Create a feature branch**
3. **Add tests** for new functionality
4. **Submit a pull request**

### **Development Setup**
```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Run tests
python -m pytest tests/

# Check code style
flake8 *.py
```

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Google Gemini API** for AI-powered query understanding
- **DuckDB** for high-performance analytics
- **Streamlit** for the beautiful web interface
- **Plotly** for interactive visualizations

### 🎯 **Roadmap**

### **Upcoming Features**
- [ ] **Natural language filters** ("sales last quarter")
- [ ] **Multi-table joins** with automatic relationship detection  
- [ ] **Saved query templates** for common patterns
- [ ] **Export functionality** (PDF, Excel, CSV)
- [ ] **Real-time data connections** (APIs, databases)
- [ ] **Advanced visualizations** (heatmaps, geographic plots, box plots)
- [ ] **Dashboard creation** (multiple charts in one view)
- [ ] **Interactive filtering** (click chart to filter other charts)

### **Graph & Visualization Improvements**
- [ ] **Custom color themes** and branding options
- [ ] **Animation transitions** for dynamic data updates  
- [ ] **3D visualizations** for complex multidimensional data
- [ ] **Geographic maps** for location-based data
- [ ] **Statistical overlays** (trend lines, confidence intervals)
- [ ] **Real-time chart updates** for streaming data

### **Performance Improvements**
- [ ] **Query caching** for repeated questions
- [ ] **Incremental loading** for large datasets
- [ ] **Background processing** for complex queries
- [ ] **Chart rendering optimization** for large datasets

---

**📧 Contact**: [Your Email]  
**🐙 Repository**: [GitHub Link]  
**📖 Documentation**: [Wiki/Docs Link]

---

> *"Turn your data questions into insights with the power of natural language."* 🚀
