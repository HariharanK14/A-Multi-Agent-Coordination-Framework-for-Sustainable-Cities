# 🚀 QUICK START GUIDE

## Smart Urban Wellness & Resilience System

### ✅ System Status
- **ML Models**: ✅ Trained and Ready
- **Datasets**: ✅ Loaded (4 datasets integrated)
- **Live Data**: ✅ Connected to WHO API & Open-Meteo
- **Agents**: ✅ Air Quality, Transportation, Health

---

## 🎯 Option 1: Run Demo (Recommended First)

See the system in action without any setup:

```bash
cd /app/code
python3 demo.py
```

This will show you:
- Data loading and preprocessing
- Live data fetching
- ML model performance
- Multi-dataset integration
- System capabilities

---

## 🖥️ Option 2: Streamlit Web Interface

### Start the Application:

```bash
cd /app/code
streamlit run streamlit_app.py --server.port 8501 --server.address 0.0.0.0
```

Or use the startup script:

```bash
cd /app/code
./start.sh
```

### Access:
- Open browser: http://localhost:8501
- Click "Initialize System" in sidebar
- Start asking questions!

### Features:
- 📊 Interactive dashboards
- 📈 Data visualizations (Plotly charts)
- 💬 Natural language queries
- 🤖 AI agent responses
- 📜 Query history
- 🎯 Model performance metrics

---

## 💻 Option 3: Command Line Interface

```bash
cd /app/code
python3 Assistant.py
```

This will:
1. Load all trained models
2. Initialize AI agents
3. Process predefined query
4. Show comprehensive analysis from all 3 agents

---

## 🔄 Update Live Data

Fetch latest data from WHO and Open-Meteo APIs:

```bash
cd /app/code
python3 tool/dynamic_loader.py
```

---

## 🧪 Retrain Models

If you want to retrain with new data:

```bash
cd /app/code

# Train all models
python3 tool/AirQuality.py
python3 tool/Transportation.py
python3 tool/Health.py
```

---

## 📊 Run Evaluation

Benchmark ML models and LLM agents:

```bash
cd /app/code
python3 evaluation.py
```

---

## 🎯 Example Queries

Try these in Streamlit or modify Assistant.py:

1. **"What is the current air quality?"**
   - Analyzes static + live AQI data
   - Shows historical trends
   - Provides health implications

2. **"How does transportation affect air quality?"**
   - Examines vehicle emissions
   - Correlates with pollution
   - Suggests mobility solutions

3. **"What are the health risks?"**
   - Analyzes WHO mortality data
   - Links to pollutant exposure
   - Recommends interventions

4. **"Complete urban analysis"**
   - Runs all 3 agents
   - Comprehensive SDG insights

---

## 📁 Project Structure

```
/app/code/
├── db/                     # All datasets (4 CSV files)
├── tool/                   # ML models + training scripts
├── agent/                  # LangChain AI agents
├── prompt/                 # Agent instructions
├── streamlit_app.py        # Web interface
├── Assistant.py            # Orchestrator
├── evaluation.py           # Benchmarking
├── demo.py                 # Quick demo
└── README.md              # Full documentation
```

---

## 🔑 Environment Setup

The system uses **Emergent LLM Key** (already configured):
- Located in: `/app/backend/.env`
- Key: `EMERGENT_LLM_KEY=sk-emergent-6Ca1dC63b2bAc0eC79`
- Works with: Gemini 3 Flash

No additional API keys needed!

---

## 📈 Model Performance

### Current Metrics:
- **Air Quality Model**: R² = 0.32 (moderate, limited data)
- **Transportation Model**: Accuracy = 0.43
- **Health Model**: R² = 0.43

*Note: Models are functional. Performance improves with more data.*

---

## 🌟 Key Features

✅ **Multi-Agent System**: 3 specialized AI agents
✅ **Live Data**: Real-time WHO & AQI feeds
✅ **Data Integration**: 4 datasets merged intelligently
✅ **ML Predictions**: Gradient Boosting models
✅ **LLM Explanations**: Gemini 3 Flash insights
✅ **Visualizations**: Interactive Plotly charts
✅ **SDG-Aligned**: Addresses SDG 3, 11, 13

---

## 🐛 Troubleshooting

### If models don't load:
```bash
cd /app/code/tool
python3 AirQuality.py
python3 Transportation.py
python3 Health.py
```

### If live data fails:
```bash
# Check internet connection, then:
python3 tool/dynamic_loader.py
```

### If Streamlit doesn't start:
```bash
pip install streamlit
streamlit run streamlit_app.py --server.port 8501
```

---

## 📚 Next Steps

1. ✅ Run `python3 demo.py` to see system in action
2. 🖥️ Start Streamlit interface for interactive use
3. 📖 Read `README.md` for detailed documentation
4. 🔧 Customize prompts in `prompt/` folder
5. 📊 Add more data to improve models

---

## 🎓 Learn More

- **Full Documentation**: `cat /app/code/README.md`
- **System Architecture**: See README.md
- **Dataset Details**: Check `db/` folder
- **Agent Prompts**: View `prompt/` files

---

**Built for SDG 3, 11, 13 | Powered by AI & ML**

For questions or issues, check the comprehensive README.md
