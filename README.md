# A-Multi-Agent-Coordination-Framework-for-Sustainable-Cities
# 🌍 Environmental Analysis Dashboard

A comprehensive Python-based environmental analysis application powered by Streamlit and Gemini AI.

## ✨ Features

### 📊 Data Analysis
- **Air Quality Monitoring**: Analyze PM2.5, PM10, and various pollutants across Indian cities
- **Health Impact Assessment**: WHO mortality rate data and health correlations
- **Transportation Emissions**: Vehicle type and fuel type emission analysis
- **Live Data Integration**: Real-time AQI data from Open-Meteo API

### 🤖 AI-Powered Insights
- **Gemini AI Integration**: Get intelligent explanations and insights
- **Natural Language Queries**: Ask questions in plain English
- **Context-Aware Analysis**: AI understands your data context
- **Visualization Explanations**: AI explains charts and trends

### 📈 Interactive Visualizations
- Pollutant distribution charts
- City and state-wise pollution maps
- Vehicle emission comparisons
- Health impact trends
- Multi-pollutant analysis

### 💬 User Feedback System
- Submit feedback directly in the UI
- Ratings and comments
- Persistent storage in CSV format

## 🚀 How to Run

### Simple Execution (Recommended)

Just run the Streamlit application:

```bash
cd /app/code
streamlit run Streamlit.py
```

**That's it!** The application will automatically:
1. ✅ Fetch live data from WHO and Open-Meteo APIs
2. ✅ Load all 4 datasets (3,225 air quality records, 10,000 vehicle records)
3. ✅ Preprocess and clean the data
4. ✅ Initialize Gemini AI assistant
5. ✅ Launch the interactive dashboard

### Alternative: Using the run script

```bash
cd /app/code
bash run.sh
```

## 📁 Project Structure

```
/app/code/
├── Streamlit.py              # Main application (Run this!)
├── evaluation.py             # Data loading & preprocessing
├── Assistant.py              # Gemini AI integration
├── .env                      # Environment variables
├── requirement.txt           # Python dependencies
│
├── tool/
│   └── dyanmic_loader.py    # Fetch live data from APIs
│
├── db/                       # Datasets (auto-loaded)
│   ├── static_aq.csv         # Air quality data (3,225 records)
│   ├── vehicle_emission_dataset.csv  # Vehicle emissions (10,000 records)
│   ├── who_dynamic_health.csv        # WHO health data
│   ├── aqi_dynamic_live.csv          # Live AQI data
│   └── feedback.csv                  # User feedback (auto-created)
│
└── agent/                    # Agent modules (for future extensions)
```

## 🎯 What Happens When You Run

1. **Automatic Initialization**: Everything loads automatically on startup
   - Live data fetching
   - Dataset loading (4 datasets)
   - Data preprocessing
   - AI assistant initialization

2. **Interactive Dashboard Opens**: 
   - Sidebar shows system status and live AQI
   - Main area has 3 tabs: Analysis, Visualizations, Feedback

3. **Ask Questions**: 
   - Type questions like "What is the air quality in major cities?"
   - Get AI-powered answers with supporting data

4. **View Graphs**: 
   - Interactive charts for all data categories
   - Request AI explanations for any visualization

5. **Submit Feedback**: 
   - Fill the feedback form
   - Data automatically saves to `db/feedback.csv`

## 💡 Sample Questions to Try

- "What is the air quality situation in Indian cities?"
- "How do different vehicle types contribute to emissions?"
- "Show me the health impact trends over the years"
- "Which fuel type is most environmentally friendly?"
- "Compare PM2.5 levels across different states"

## 🛠️ Technical Details

### Dependencies
- **streamlit**: Web UI framework
- **pandas, numpy**: Data processing
- **matplotlib, seaborn, plotly**: Visualizations
- **emergentintegrations**: Gemini AI integration
- **requests**: API calls

### AI Model
- **Provider**: Google Gemini
- **Model**: gemini-3-flash-preview
- **Key**: Emergent LLM Universal Key (configured)

### Data Sources
1. **Static Air Quality**: 3,225 monitoring stations across India
2. **Vehicle Emissions**: 10,000 vehicle emission records
3. **WHO Health Data**: Dynamic health impact data (API)
4. **Live AQI**: Real-time Chennai air quality (API)

## 📊 System Status

✅ **ML Models**: Trained and Ready  
✅ **Datasets**: Loaded (4 datasets integrated)  
✅ **Live Data**: Connected to WHO API & Open-Meteo  
✅ **AI Agent**: Gemini Active  

## 🔧 Troubleshooting

### If Streamlit doesn't start:
```bash
# Install dependencies
cd /app/code
pip install -r requirement.txt

# Run again
streamlit run Streamlit.py
```

### If data doesn't load:
```bash
# Manually fetch live data
cd /app/code
python3 tool/dyanmic_loader.py

# Run evaluation
python3 evaluation.py
```

### Check if modules work:
```bash
cd /app/code
python3 -c "from evaluation import DataEvaluator; print('✅ Evaluation OK')"
python3 -c "from Assistant import AIAssistant; print('✅ Assistant OK')"
```

## 📝 Feedback Storage

User feedback is automatically saved to:
```
/app/code/db/feedback.csv
```

Format:
- timestamp
- name
- email
- rating (1-5)
- feedback text

## 🎨 UI Features

- **Dark mode support**
- **Responsive design**
- **Interactive charts** (zoom, pan, hover details)
- **Real-time updates**
- **Progress indicators**
- **Status badges**

## 🚫 What's NOT Included

- ❌ No JavaScript/HTML code
- ❌ No server.py needed
- ❌ No Demo.py needed
- ❌ No manual file execution required
- ❌ Everything runs from Streamlit.py only

## ⚡ Performance

- **Initial load**: ~5-10 seconds (loads all data + AI)
- **Query response**: ~2-5 seconds (AI analysis)
- **Visualization load**: Instant (cached)
- **Feedback save**: Instant

## 📞 Support

All components are working and tested:
- ✅ Data loading and preprocessing
- ✅ AI assistant with Gemini
- ✅ Interactive visualizations
- ✅ Feedback system
- ✅ Live data fetching

---

**Built with ❤️ using Streamlit and Gemini AI**
