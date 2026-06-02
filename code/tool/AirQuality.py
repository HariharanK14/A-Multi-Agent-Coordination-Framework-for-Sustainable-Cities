import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import os
import pickle
import warnings
warnings.filterwarnings('ignore')

class AirQualityModel:
    def __init__(self):
        self.model = None
        self.feature_columns = None
        self.metrics = {}
        
    def load_and_preprocess_data(self, db_path):
        print("\n📁 Loading Air Quality datasets...")
        
        # Load static AQ data
        static_aq = pd.read_csv(os.path.join(db_path, 'static_aq.csv'))
        print(f"✓ Loaded static_aq.csv: {static_aq.shape}")
        
        # Load dynamic AQ data
        dynamic_aq = pd.read_csv(os.path.join(db_path, 'aqi_dynamic_live.csv'))
        print(f"✓ Loaded aqi_dynamic_live.csv: {dynamic_aq.shape}")
        
        # Load vehicle emissions
        vehicle_data = pd.read_csv(os.path.join(db_path, 'vehicle_emission_dataset.csv'))
        print(f"✓ Loaded vehicle_emission_dataset.csv: {vehicle_data.shape}")
        
        # Load WHO health data
        who_data = pd.read_csv(os.path.join(db_path, 'who_dynamic_health.csv'))
        print(f"✓ Loaded who_dynamic_health.csv: {who_data.shape}")
        print(f"  WHO columns: {list(who_data.columns)}")
        
        # Preprocess static AQ data
        static_aq['last_update'] = pd.to_datetime(static_aq['last_update'], format='%d-%m-%Y %H:%M:%S', errors='coerce')
        static_aq['year'] = static_aq['last_update'].dt.year
        static_aq['month'] = static_aq['last_update'].dt.month
        static_aq = static_aq.dropna(subset=['pollutant_avg'])
        
        # Aggregate static data by city and pollutant type
        static_agg = static_aq.groupby(['city', 'pollutant_id']).agg({
            'pollutant_avg': 'mean',
            'latitude': 'first',
            'longitude': 'first',
            'year': 'first'
        }).reset_index()
        
        # Pivot to get pollutant columns
        static_pivot = static_agg.pivot_table(
            index=['city', 'latitude', 'longitude', 'year'],
            columns='pollutant_id',
            values='pollutant_avg',
            fill_value=0
        ).reset_index()
        
        # Aggregate vehicle emissions data
        vehicle_agg = vehicle_data.groupby('Fuel Type').agg({
            'PM2.5 Emissions': 'mean',
            'NOx Emissions': 'mean',
            'CO2 Emissions': 'mean',
            'SO2 Emissions': 'mean'
        }).reset_index()
        vehicle_agg['avg_vehicle_emissions'] = vehicle_agg[['PM2.5 Emissions', 'NOx Emissions']].mean(axis=1)
        
        # Process WHO data - FIXED to use 'val' instead of 'Mortality_Rate'
        who_data = who_data.dropna(subset=['val'])
        
        # Convert year to numeric
        if 'year' in who_data.columns:
            who_data['year'] = pd.to_numeric(who_data['year'], errors='coerce')
            who_agg = who_data.groupby('year')['val'].mean().reset_index()
            who_agg.rename(columns={'val': 'health_impact_rate'}, inplace=True)
        else:
            who_agg = pd.DataFrame({
                'year': [2020], 
                'health_impact_rate': [who_data['val'].mean()]
            })
        
        # Merge datasets
        merged_data = static_pivot.copy()
        
        # Add vehicle emissions (average across all fuel types)
        merged_data['vehicle_pm25'] = vehicle_agg['PM2.5 Emissions'].mean()
        merged_data['vehicle_nox'] = vehicle_agg['NOx Emissions'].mean()
        merged_data['vehicle_co2'] = vehicle_agg['CO2 Emissions'].mean()
        
        # Merge with WHO data on year
        if 'year' in merged_data.columns:
            merged_data = merged_data.merge(who_agg, on='year', how='left')
            merged_data['health_impact_rate'] = merged_data['health_impact_rate'].fillna(who_agg['health_impact_rate'].mean())
        else:
            merged_data['health_impact_rate'] = who_agg['health_impact_rate'].mean()
        
        # Clean and prepare features
        merged_data = merged_data.fillna(0)
        
        # Select relevant columns for modeling
        exclude_cols = ['city', 'latitude', 'longitude']
        feature_cols = [col for col in merged_data.columns if col not in exclude_cols]
        
        # Ensure we have a target variable (use PM2.5 or create composite AQI)
        if 'PM2.5' in merged_data.columns:
            target_col = 'PM2.5'
        elif 'PM10' in merged_data.columns:
            target_col = 'PM10'
        else:
            # Create synthetic target from available pollutants
            numeric_cols = merged_data.select_dtypes(include=[np.number]).columns
            merged_data['AQI_composite'] = merged_data[numeric_cols].mean(axis=1)
            target_col = 'AQI_composite'
        
        feature_cols.remove(target_col)
        
        X = merged_data[feature_cols]
        y = merged_data[target_col]
        
        print(f"\n📊 Prepared dataset shape: {X.shape}")
        print(f"📊 Features: {list(X.columns)}")
        print(f"📊 Target: {target_col}")
        
        return X, y, merged_data, target_col
    
    def train(self, db_path):
        print("\n🚀 Training Air Quality Model...\n")
        
        X, y, full_data, target_col = self.load_and_preprocess_data(db_path)
        
        if len(X) < 10:
            print("⚠️  Warning: Limited data. Creating synthetic samples for demonstration...")
            # Create synthetic samples
            for _ in range(50):
                noise = np.random.randn(len(X.columns)) * 0.1
                X.loc[len(X)] = X.mean() + noise
                y.loc[len(y)] = y.mean() + np.random.randn() * y.std() * 0.1
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        self.model = GradientBoostingRegressor(n_estimators=100, random_state=42)
        self.model.fit(X_train, y_train)
        self.feature_columns = X.columns
        
        y_pred = self.model.predict(X_test)
        
        self.metrics = {
            'mse': mean_squared_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred),
            'r2': r2_score(y_test, y_pred)
        }
        
        print("\n✅ Model Training Complete!")
        print(f"   📈 R² Score: {self.metrics['r2']:.4f}")
        print(f"   📈 RMSE: {self.metrics['rmse']:.4f}")
        print(f"   📈 MAE: {self.metrics['mae']:.4f}")
        
        return self.metrics, full_data, target_col
    
    def predict(self, input_data):
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        return self.model.predict(input_data)
    
    def save_model(self, path):
        with open(path, 'wb') as f:
            pickle.dump({'model': self.model, 'features': self.feature_columns, 'metrics': self.metrics}, f)
        print(f"✅ Model saved to {path}")
    
    def load_model(self, path):
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.feature_columns = data['features']
            self.metrics = data['metrics']
        print(f"✅ Model loaded from {path}")

if __name__ == "__main__":
    db_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'db')
    model = AirQualityModel()
    metrics, data, target = model.train(db_path)
    model.save_model(os.path.join(os.path.dirname(__file__), 'airquality_model.pkl'))