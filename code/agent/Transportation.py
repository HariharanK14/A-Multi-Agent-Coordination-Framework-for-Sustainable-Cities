import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
import pandas as pd
import json
from dotenv import load_dotenv
from prompt.Transportation_pmpt import TRANSPORTATION_PROMPT

load_dotenv()

class TransportationAgent:
    def __init__(self, api_key=None):
        self.api_key = api_key or os.getenv('GROQ_API_KEY')
        if not self.api_key:
            raise ValueError("API key not found. Set GROQ_API_KEY environment variable.")
        
        self.llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            api_key=self.api_key,
            temperature=0.3
        )
        self.system_prompt = TRANSPORTATION_PROMPT
    
    def analyze(self, ml_predictions, raw_data, metrics):
        """
        Analyze ML model outputs and provide mobility insights
        
        Args:
            ml_predictions: Predictions from the ML model
            raw_data: Original dataset used for predictions
            metrics: Model performance metrics
        """
        
        # Prepare data summary
        emission_categories = raw_data['Emission Level'].value_counts().to_dict() if 'Emission Level' in raw_data.columns else {}
        
        data_summary = {
            'dataset_size': len(raw_data),
            'model_performance': metrics,
            'emission_distribution': emission_categories,
            'avg_emissions': {
                'PM2.5': raw_data['PM2.5 Emissions'].mean() if 'PM2.5 Emissions' in raw_data.columns else 'N/A',
                'NOx': raw_data['NOx Emissions'].mean() if 'NOx Emissions' in raw_data.columns else 'N/A',
                'CO2': raw_data['CO2 Emissions'].mean() if 'CO2 Emissions' in raw_data.columns else 'N/A'
            }
        }
        
        # Create analysis prompt
        analysis_prompt = f"""
        Based on the Transportation & Mobility ML model analysis:
        
        Model Performance Metrics:
        - Accuracy: {metrics.get('accuracy', 'N/A')}
        - F1 Score: {metrics.get('f1_score', 'N/A')}
        
        Dataset Overview:
        - Total vehicle records analyzed: {data_summary['dataset_size']}
        - Emission Level Distribution: {emission_categories}
        
        Average Emissions by Type:
        - PM2.5: {data_summary['avg_emissions']['PM2.5']}
        - NOx: {data_summary['avg_emissions']['NOx']}
        - CO2: {data_summary['avg_emissions']['CO2']}
        
        Key Features Analyzed:
        - Vehicle types, fuel types, engine sizes
        - Traffic conditions and road types
        - Speed, acceleration patterns
        - Environmental conditions
        
        Please provide a comprehensive analysis addressing:
        1. Emission profile by vehicle and fuel type
        2. Critical factors affecting emissions
        3. Impact on urban air quality
        4. Comparative analysis of mobility scenarios
        5. Sustainable transportation recommendations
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
    agent = TransportationAgent()
    test_metrics = {'accuracy': 0.92, 'f1_score': 0.91}
    test_data = pd.DataFrame({
        'Vehicle Type': ['Car', 'Truck', 'Bus'],
        'Emission Level': ['Medium', 'High', 'High'],
        'PM2.5 Emissions': [45, 120, 180],
        'NOx Emissions': [23, 67, 89],
        'CO2 Emissions': [150, 300, 450]
    })
    
    result = agent.analyze(None, test_data, test_metrics)
    print(result)