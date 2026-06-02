"""
Data Evaluation and Analysis Engine
Handles all data loading, preprocessing, and ML model coordination
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime

class DataEvaluator:
    def __init__(self):
        self.db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'db')
        
        # Dataset storage
        self.static_aq_df = None
        self.dynamic_aq_df = None
        self.vehicle_df = None
        self.who_health_df = None
        
        # ML Models
        self.pollution_predictor = None
        self.health_impact_predictor = None
        self.emission_classifier = None
        
        self.model_trained = False
    
    def load_all_datasets(self):
        """Load all available datasets"""
        print("\n📂 Loading all datasets...")
        
        try:
            # Static Air Quality Data
            static_path = os.path.join(self.db_path, 'static_aq.csv')
            if os.path.exists(static_path):
                self.static_aq_df = pd.read_csv(static_path)
                print(f"✅ Static AQ: {self.static_aq_df.shape}")
            
            # Dynamic Air Quality Data
            dynamic_path = os.path.join(self.db_path, 'aqi_dynamic_live.csv')
            if os.path.exists(dynamic_path):
                self.dynamic_aq_df = pd.read_csv(dynamic_path)
                print(f"✅ Dynamic AQ: {self.dynamic_aq_df.shape}")
            
            # Vehicle Emissions Data
            vehicle_path = os.path.join(self.db_path, 'vehicle_emission_dataset.csv')
            if os.path.exists(vehicle_path):
                self.vehicle_df = pd.read_csv(vehicle_path)
                print(f"✅ Vehicle Data: {self.vehicle_df.shape}")
            
            # WHO Health Data
            who_path = os.path.join(self.db_path, 'who_dynamic_health.csv')
            if os.path.exists(who_path):
                self.who_health_df = pd.read_csv(who_path)
                # Ensure critical columns exist
                required_cols = ['year', 'sex_name', 'cause_name', 'rei_name', 
                               'measure_name', 'val']
                
                for col in required_cols:
                    if col not in self.who_health_df.columns:
                        print(f"⚠️ Adding missing column: {col}")
                        if col == 'rei_name':
                            self.who_health_df['rei_name'] = 'Air pollution'
                        elif col == 'measure_name':
                            self.who_health_df['measure_name'] = 'Deaths'
                        elif col == 'cause_name':
                            self.who_health_df['cause_name'] = 'All causes'
                        elif col == 'sex_name':
                            self.who_health_df['sex_name'] = 'Both sexes'
                        elif col == 'age_name':
                            self.who_health_df['age_name'] = 'All ages'
                        else:
                            self.who_health_df[col] = None
                
                print(f"✅ WHO Health: {self.who_health_df.shape}")
                print(f"   Columns: {list(self.who_health_df.columns)}")
            
            print("✅ All datasets loaded successfully!")
            return True
            
        except Exception as e:
            print(f"❌ Error loading datasets: {e}")
            return False
    
    def preprocess_data(self):
        """Preprocess all datasets"""
        print("\n🔧 Preprocessing datasets...")
        
        try:
            # Preprocess Static AQ
            if self.static_aq_df is not None:
                self.static_aq_df['last_update'] = pd.to_datetime(
                    self.static_aq_df['last_update'], 
                    format='%d-%m-%Y %H:%M:%S', 
                    errors='coerce'
                )
                self.static_aq_df['year'] = self.static_aq_df['last_update'].dt.year
                self.static_aq_df['month'] = self.static_aq_df['last_update'].dt.month
                
            # Preprocess WHO Health Data
            if self.who_health_df is not None:
                # Ensure year is numeric
                if 'year' in self.who_health_df.columns:
                    self.who_health_df['year'] = pd.to_numeric(
                        self.who_health_df['year'], 
                        errors='coerce'
                    )
                
                # Ensure val is numeric
                if 'val' in self.who_health_df.columns:
                    self.who_health_df['val'] = pd.to_numeric(
                        self.who_health_df['val'], 
                        errors='coerce'
                    )
                
                # Fill missing values
                self.who_health_df = self.who_health_df.fillna({
                    'rei_name': 'Unknown',
                    'cause_name': 'Unknown',
                    'sex_name': 'Both sexes',
                    'age_name': 'All ages',
                    'measure_name': 'Deaths'
                })
            
            print("✅ Preprocessing complete!")
            return True
            
        except Exception as e:
            print(f"❌ Error preprocessing: {e}")
            return False
    
    def train_ml_models(self):
        """Train all ML models"""
        print("\n🤖 Training ML Models...")
        
        try:
            # Import ML model classes
            from tool.AirQuality import AirQualityModel
            from tool.Health import HealthModel
            from tool.Transportation import TransportationModel
            
            # Train Air Quality Model
            print("\n1️⃣ Training Air Quality Model...")
            aq_model = AirQualityModel()
            aq_metrics, _, _ = aq_model.train(self.db_path)
            self.pollution_predictor = aq_model
            
            # Train Health Model
            print("\n2️⃣ Training Health Impact Model...")
            health_model = HealthModel()
            health_metrics, _ = health_model.train(self.db_path)
            self.health_impact_predictor = health_model
            
            # Train Transportation Model
            print("\n3️⃣ Training Transportation Model...")
            transport_model = TransportationModel()
            transport_metrics, _ = transport_model.train(self.db_path)
            self.emission_classifier = transport_model
            
            self.model_trained = True
            print("\n✅ All ML models trained successfully!")
            return True
            
        except Exception as e:
            print(f"❌ Error training models: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def get_air_quality_stats(self):
        """Get air quality statistics"""
        if self.static_aq_df is None or self.static_aq_df.empty:
            return {}
        
        return {
            'cities': self.static_aq_df['city'].nunique() if 'city' in self.static_aq_df.columns else 0,
            'states': self.static_aq_df['state'].nunique() if 'state' in self.static_aq_df.columns else 0,
            'total_records': len(self.static_aq_df),
            'avg_pollution': self.static_aq_df['pollutant_avg'].mean() if 'pollutant_avg' in self.static_aq_df.columns else 0,
            'pollutants': list(self.static_aq_df['pollutant_id'].unique()) if 'pollutant_id' in self.static_aq_df.columns else []
        }
    
    def get_vehicle_stats(self):
        """Get vehicle emission statistics"""
        if self.vehicle_df is None or self.vehicle_df.empty:
            return {}
        
        return {
            'total_vehicles': len(self.vehicle_df),
            'avg_co2': self.vehicle_df['CO2 Emissions'].mean() if 'CO2 Emissions' in self.vehicle_df.columns else 0,
            'avg_pm25': self.vehicle_df['PM2.5 Emissions'].mean() if 'PM2.5 Emissions' in self.vehicle_df.columns else 0,
            'avg_nox': self.vehicle_df['NOx Emissions'].mean() if 'NOx Emissions' in self.vehicle_df.columns else 0,
            'vehicle_types': list(self.vehicle_df['Vehicle Type'].unique()) if 'Vehicle Type' in self.vehicle_df.columns else []
        }
    
    def get_health_stats(self):
        """Get health impact statistics"""
        if self.who_health_df is None or self.who_health_df.empty:
            return {}
        
        return {
            'total_records': len(self.who_health_df),
            'avg_death_rate': self.who_health_df['val'].mean() if 'val' in self.who_health_df.columns else 0,
            'causes': list(self.who_health_df['cause_name'].unique()) if 'cause_name' in self.who_health_df.columns else [],
            'years': list(self.who_health_df['year'].unique()) if 'year' in self.who_health_df.columns else []
        }
    
    def get_live_aqi_data(self):
        """Get latest live AQI data"""
        if self.dynamic_aq_df is None or self.dynamic_aq_df.empty:
            return {}
        
        latest = self.dynamic_aq_df.iloc[-1]
        return {
            'city': latest.get('city', 'N/A'),
            'pm2_5': latest.get('pm2_5', 'N/A'),
            'pm10': latest.get('pm10', 'N/A'),
            'no2': latest.get('no2', 'N/A'),
            'timestamp': latest.get('timestamp', 'N/A')
        }
    
    def get_integrated_insights(self):
        """Generate integrated insights across datasets"""
        insights = {}
        
        # Vehicle-Air Quality Correlation
        if self.vehicle_df is not None and self.static_aq_df is not None:
            insights['vehicle_air_correlation'] = {
                'avg_vehicle_pm25': self.vehicle_df['PM2.5 Emissions'].mean() if 'PM2.5 Emissions' in self.vehicle_df.columns else 0,
                'avg_air_pollution': self.static_aq_df['pollutant_avg'].mean() if 'pollutant_avg' in self.static_aq_df.columns else 0,
                'high_emission_vehicles': len(self.vehicle_df[self.vehicle_df['PM2.5 Emissions'] > 100]) if 'PM2.5 Emissions' in self.vehicle_df.columns else 0
            }
        
        # Pollution-Health Correlation
        if self.who_health_df is not None:
            air_pollution_data = self.who_health_df[
                self.who_health_df['rei_name'].str.contains('Air pollution', na=False, case=False)
            ] if 'rei_name' in self.who_health_df.columns else pd.DataFrame()
            
            if not air_pollution_data.empty:
                insights['pollution_health_correlation'] = {
                    'total_air_pollution_cases': len(air_pollution_data),
                    'avg_death_percentage': air_pollution_data['val'].mean() if 'val' in air_pollution_data.columns else 0,
                    'most_affected_causes': air_pollution_data.groupby('cause_name')['val'].mean().to_dict() if 'cause_name' in air_pollution_data.columns else {}
                }
        
        return insights
    
    def analyze_query(self, query):
        """Analyze user query and return relevant data"""
        query_lower = query.lower()
        results = {
            'query_type': [],
            'air_quality': None,
            'transportation': None,
            'health': None,
            'integrated_insights': None
        }
        
        # Determine query type
        if any(word in query_lower for word in ['air', 'pollution', 'quality', 'pm2.5', 'pm10', 'aqi']):
            results['query_type'].append('air_quality')
            results['air_quality'] = self.get_air_quality_stats()
        
        if any(word in query_lower for word in ['vehicle', 'transport', 'emission', 'car', 'traffic']):
            results['query_type'].append('transportation')
            results['transportation'] = self.get_vehicle_stats()
        
        if any(word in query_lower for word in ['health', 'death', 'disease', 'mortality', 'impact']):
            results['query_type'].append('health')
            results['health'] = self.get_health_stats()
        
        # Get integrated insights
        results['integrated_insights'] = self.get_integrated_insights()
        
        return results