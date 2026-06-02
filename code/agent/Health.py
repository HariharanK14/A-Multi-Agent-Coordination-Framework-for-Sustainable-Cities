import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
import pandas as pd
import json
from dotenv import load_dotenv
from prompt.Health_pmpt import HEALTH_PROMPT

load_dotenv()

class HealthAgent:
    def __init__(self, api_key=None):
        self.api_key = api_key or os.getenv('GROQ_API_KEY')
        if not self.api_key:
            raise ValueError("API key not found. Set GROQ_API_KEY environment variable.")
        
        self.llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            api_key=self.api_key,
            temperature=0.3
        )
        self.system_prompt = HEALTH_PROMPT
    
    def analyze(self, ml_predictions, raw_data, metrics):
        """
        Analyze ML model outputs and provide health insights
        
        Args:
            ml_predictions: Predictions from the ML model
            raw_data: Original dataset used for predictions (now includes one-hot encoded features)
            metrics: Model performance metrics
        """
        
        # Identify the primary measure_name from one-hot encoded columns
        measure_names_present = [col.replace('measure_name_', '') for col in raw_data.columns if col.startswith('measure_name_')]
        
        # Determine the primary measure being analyzed
        primary_measure = "health impact"
        if 'measure_name_Deaths' in raw_data.columns and raw_data['measure_name_Deaths'].any():
            primary_measure = "Deaths"
        elif 'measure_name_DALYs (Disability-Adjusted Life Years)' in raw_data.columns and raw_data['measure_name_DALYs (Disability-Adjusted Life Years)'].any():
            primary_measure = "DALYs (Disability-Adjusted Life Years)"

        # Prepare data summary
        data_summary = {
            'dataset_size': len(raw_data),
            'model_performance': metrics,
            'avg_impact_value': raw_data['val'].mean() if 'val' in raw_data.columns else 'N/A',
            'impact_trend': 'increasing' if len(raw_data) > 1 and raw_data['val'].iloc[-1] > raw_data['val'].iloc[0] else 'stable/decreasing',
            'primary_measure_name': primary_measure
        }
        
        # Create analysis prompt
        analysis_prompt = f"""
        Based on the Public Health Impact ML model analysis:
        
        Model Performance Metrics:
        - R² Score: {metrics.get('r2', 'N/A')}
        - RMSE: {metrics.get('rmse', 'N/A')}
        - MAE: {metrics.get('mae', 'N/A')}
        
        Health Data Overview:
        - Total records analyzed: {data_summary['dataset_size']}
        - Average {data_summary['primary_measure_name']} Value: {data_summary['avg_impact_value']}
        - Trend in {data_summary['primary_measure_name']} Value: {data_summary['impact_trend']}
        
        Environmental Factors Analyzed:
        - Air quality metrics (PM2.5, PM10, NO2, CO, etc.)
        - Vehicle emission contributions
        - Temporal patterns and seasonal variations
        
        Data Source: WHO Global Health Observatory (Air pollution health impact data for India, including {', '.join(measure_names_present)})
        
        Please provide a comprehensive analysis addressing:
        1. Current health risk assessment based on {data_summary['primary_measure_name']} data
        2. Environmental factors contributing to health impacts
        3. Vulnerable populations and high-risk scenarios
        4. Critical intervention thresholds
        5. Health-protective policy recommendations for SDG 3 (Good Health and Well-being)
        """
        
        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=analysis_prompt)
        ]
        
        response = self.llm.invoke(messages)
        return response.content
    
    def quick_insight(self, query, context_data):
        """
        Provide quick insights based on user query
        """
        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=f"Query: {query}\n\nContext Data: {context_data}")
        ]
        
        response = self.llm.invoke(messages)
        return response.content

if __name__ == "__main__":
    # Test the agent
    agent = HealthAgent()
    test_metrics = {'r2': 0.78, 'rmse': 45.2, 'mae': 32.1}
    # Create a dummy dataframe that mimics the structure after preprocessing
    test_data = pd.DataFrame({
        'year': [2018, 2019, 2020],
        'val': [120, 145, 167],
        'measure_name_Deaths': [1, 1, 1],
        'measure_name_DALYs (Disability-Adjusted Life Years)': [0, 0, 0],
        'PM2.5': [45, 67, 89],
        'pollutant_id_NO2': [10, 12, 15]
    })
    
    result = agent.analyze(None, test_data, test_metrics)
    print(result)