#!/bin/bash
# Execution Script for Environmental Analysis Dashboard

echo "=================================================="
echo "🌍 Environmental Analysis Dashboard"
echo "=================================================="
echo ""

# Navigate to code directory
cd /app/code

echo "📋 Step 1: Fetching Live Data..."
python3 tool/dyanmic_loader.py
echo ""

echo "📊 Step 2: Running Data Evaluation..."
python3 evaluation.py
echo ""

echo "🚀 Step 3: Starting Streamlit Application..."
echo ""
echo "=================================================="
echo "✅ Application is ready!"
echo "=================================================="
echo ""
echo "📱 Access the dashboard in your browser"
echo "🔗 The application will load automatically"
echo ""
echo "Features Available:"
echo "  ✓ Ask questions about Air Quality, Health, Transportation"
echo "  ✓ View interactive visualizations and graphs"
echo "  ✓ Get AI-powered explanations (Gemini)"
echo "  ✓ Submit feedback (saved to db/feedback.csv)"
echo ""
echo "=================================================="
echo ""

# Run Streamlit
streamlit run Streamlit.py --server.port 8501 --server.address 0.0.0.0
