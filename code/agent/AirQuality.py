import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
import pandas as pd
import json
from dotenv import load_dotenv
from prompt.AirQuality_pmpt import AIR_QUALITY_PROMPT

load_dotenv()

class AirQualityAgent:
    def __init__(self, api_key=None):
        self.api_key = api_key or os.getenv('GROQ_API_KEY')
        if not self.api_key:
            raise ValueError("API key not found. Set GROQ_API_KEY environment variable.")
        
        self.llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            api_key=self.api_key,
            temperature=0.3
        )
        self.system_prompt = AIR_QUALITY_PROMPT
    
    def analyze(self, ml_predictions, raw_data, metrics):
        """
        Analyze ML model outputs and provide insights
        
        Args:
            ml_predictions: Predictions from the ML model
            raw_data: Original dataset used for predictions
            metrics: Model performance metrics
        """
        
        # Prepare data summary
        data_summary = {
            'dataset_size': len(raw_data),
            'model_performance': metrics,
            'key_statistics': raw_data.describe().to_dict() if hasattr(raw_data, 'describe') else {},
        }
        
        # Create analysis prompt
        analysis_prompt = f"""
        Based on the Air Quality ML model analysis:
        
        Model Performance Metrics:
        - R² Score: {metrics.get('r2', 'N/A')}
        - RMSE: {metrics.get('rmse', 'N/A')}
        - MAE: {metrics.get('mae', 'N/A')}
        
        Dataset Overview:
        - Total records analyzed: {data_summary['dataset_size']}
        - Features: {list(raw_data.columns) if hasattr(raw_data, 'columns') else 'N/A'}
        
        Key Findings from Data:
        {json.dumps(data_summary['key_statistics'], indent=2)}
        
        Please provide a comprehensive analysis addressing:
        1. Current air quality status interpretation
        2. Historical trends and patterns
        3. Contributing factors (especially from transportation/mobility)
        4. Health impact assessment
        5. Specific, actionable recommendations for urban planning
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
    agent = AirQualityAgent()
    test_metrics = {'r2': 0.85, 'rmse': 12.5, 'mae': 8.3}
    test_data = pd.DataFrame({'PM2.5': [45, 67, 89], 'PM10': [78, 90, 120]})
    
    result = agent.analyze(None, test_data, test_metrics)
    print(result)