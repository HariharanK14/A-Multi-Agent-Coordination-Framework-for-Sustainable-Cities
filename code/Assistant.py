"""
AI Assistant Module using Groq API
Provides intelligent analysis and explanations
"""

import os
from groq import Groq
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class AIAssistant:
    def __init__(self):
        # Use the provided Groq API key
        self.api_key = os.getenv('GROQ_API_KEY', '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')
        
        if not self.api_key:
            print("⚠️ WARNING: No Groq API Key found")
            self.client = None
            return

        try:
            self.client = Groq(api_key=self.api_key)
            print("✅ AI Assistant initialized with Groq")
        except Exception as e:
            print(f"❌ Error initializing AI Assistant: {e}")
            self.client = None

        self.system_instructions = """You are an expert environmental analyst specializing in:
        - Air Quality Analysis (PM2.5, PM10, pollutants, AQI)
        - Health Impact Assessment (mortality rates, disease correlation, deaths by causes)
        - Transportation Emissions (vehicle types, fuel types, emission levels)
        - Risk Factors Analysis (air pollution impact, particulate matter)
        
        Provide clear, data-driven insights. Use bullet points for key findings.
        Be concise but thorough. Focus on actionable recommendations.
        Analyze correlations between air quality, vehicle emissions, and health impacts."""
    
    def analyze(self, query, data_context):
        """Analyze query with data context"""
        if not self.client:
            return "Error: Groq API Key not configured."

        try:
            # Construct the prompt
            full_prompt = f"""
            {self.system_instructions}

            User Query: {query}

            Data Context:
            {data_context}

            Provide a comprehensive analysis with:
            1. Key Findings (3-5 bullet points)
            2. Data Insights (what the numbers reveal)
            3. Health/Environmental Impact
            4. Correlations between datasets
            5. Recommendations
            """
            
            chat_completion = self.client.chat.completions.create(
                messages=[
                    {
                        "role": "user",
                        "content": full_prompt,
                    }
                ],
                model="llama-3.3-70b-versatile",
                temperature=0.7,
                max_tokens=2000,
            )
            
            return chat_completion.choices[0].message.content
        except Exception as e:
            return f"Error generating analysis: {str(e)}"
    
    def explain_visualization(self, chart_type, data_summary):
        """Explain a visualization"""
        if not self.client:
            return "Error: Groq API Key not configured."

        try:
            prompt = f"""
            {self.system_instructions}
            
            Explain this {chart_type} chart in simple terms:

            Data Summary:
            {data_summary}

            Provide:
            1. What the chart shows (2-3 sentences)
            2. Key patterns or trends
            3. What this means for health/environment
            4. Any correlations with other factors
            """
            
            chat_completion = self.client.chat.completions.create(
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                model="llama-3.3-70b-versatile",
                temperature=0.7,
                max_tokens=1000,
            )
            
            return chat_completion.choices[0].message.content
        except Exception as e:
            return f"Error generating explanation: {str(e)}"

if __name__ == "__main__":
    # Test block
    assistant = AIAssistant()
    if assistant.client:
        print("Testing connection...")
        test_result = assistant.analyze("Test query", "Context: Data is good.")
        print(test_result)
