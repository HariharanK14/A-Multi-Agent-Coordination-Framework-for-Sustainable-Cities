# 🚀 QUICK START GUIDE

## Run the Application

### Method 1: Direct Execution (Recommended)
```bash
cd /app/code
streamlit run Streamlit.py
```

### Method 2: Using run script
```bash
cd /app/code
bash run.sh
```

## That's It! 🎉

The application will automatically:
1. Fetch live data from APIs
2. Load and preprocess all datasets
3. Initialize AI assistant
4. Open in your browser

## What You'll See

### Sidebar (Left)
- ✅ System status indicators
- 🌐 Live AQI data (Chennai)
- 📊 Dataset statistics

### Main Area (3 Tabs)

#### 1. 🔍 Analysis Tab
- **Ask questions** about air quality, health, transportation
- Get **AI-powered answers** with data
- See **supporting statistics**

#### 2. 📊 Visualizations Tab
- View **interactive charts and graphs**
- Filter by category (Air Quality, Vehicle, Health, All)
- Request **AI explanations** for each chart

#### 3. 💬 Feedback Tab
- **Submit feedback** (name, email, rating, comments)
- Data saves to `db/feedback.csv`
- View **recent feedback** from others

## Sample Questions to Try

```
What is the air quality situation in major cities?
How do vehicle emissions impact health?
Compare emissions between electric and petrol vehicles
Show mortality rate trends over the years
Which pollutants are most common in India?
```

## System Requirements

- ✅ Python 3.6+
- ✅ Internet connection (for live data & AI)
- ✅ ~2GB RAM
- ✅ All dependencies installed automatically

## Features at a Glance

| Feature | Status | Details |
|---------|--------|---------|
| 📊 Data Loading | ✅ Auto | 4 datasets, 13,000+ records |
| 🌐 Live Data | ✅ Auto | WHO + Open-Meteo APIs |
| 🤖 AI Analysis | ✅ Active | Gemini 3 Flash |
| 📈 Visualizations | ✅ Ready | 10+ interactive charts |
| 💬 Feedback | ✅ Active | Saves to CSV |

## Troubleshooting

### Port already in use?
```bash
streamlit run Streamlit.py --server.port 8502
```

### Dependencies missing?
```bash
pip install -r requirement.txt
```

### Data not loading?
```bash
python3 tool/dyanmic_loader.py
python3 evaluation.py
```

## File Locations

- **Application**: `/app/code/Streamlit.py`
- **Datasets**: `/app/code/db/`
- **Feedback**: `/app/code/db/feedback.csv`
- **Config**: `/app/code/.env`

---

**Everything is ready! Just run Streamlit.py and enjoy! 🎉**
