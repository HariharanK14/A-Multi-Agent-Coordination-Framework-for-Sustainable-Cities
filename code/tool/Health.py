import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import os
import pickle
import warnings
warnings.filterwarnings('ignore')

class HealthModel:
    def __init__(self):
        self.model = None
        self.feature_columns = None
        self.metrics = {}
        
    def load_and_preprocess_data(self, db_path):
        print("\n📁 Loading Health & Environmental datasets...")
        
        # Load WHO health data
        who_data = pd.read_csv(os.path.join(db_path, 'who_dynamic_health.csv'))
        print(f"✓ Loaded who_dynamic_health.csv: {who_data.shape}")
        print(f"  Columns: {list(who_data.columns)}")
        
        # Load static AQ data
        static_aq = pd.read_csv(os.path.join(db_path, 'static_aq.csv'))
        print(f"✓ Loaded static_aq.csv: {static_aq.shape}")
        
        # Load vehicle emissions
        vehicle_data = pd.read_csv(os.path.join(db_path, 'vehicle_emission_dataset.csv'))
        print(f"✓ Loaded vehicle_emission_dataset.csv: {vehicle_data.shape}")
        
        # Process WHO data - keep relevant columns
        # Use 'val' as the target, not 'Mortality_Rate'
        required_cols = ['year', 'val']
        optional_cols = ['measure_name', 'sex_name', 'age_name', 'cause_name', 'rei_name', 'metric_name']
        
        # Keep only columns that exist
        cols_to_keep = required_cols.copy()
        for col in optional_cols:
            if col in who_data.columns:
                cols_to_keep.append(col)
        
        who_data_processed = who_data[cols_to_keep].copy()
        who_data_processed = who_data_processed.dropna(subset=['val'])
        
        # Convert year to numeric
        who_data_processed['year'] = pd.to_numeric(who_data_processed['year'], errors='coerce')
        who_data_processed = who_data_processed.dropna(subset=['year'])
        
        # One-hot encode categorical features if they exist
        categorical_cols = [col for col in optional_cols if col in who_data_processed.columns]
        if categorical_cols:
            who_data_processed = pd.get_dummies(who_data_processed, columns=categorical_cols, drop_first=True)
        
        # Process static AQ data
        static_aq['last_update'] = pd.to_datetime(static_aq['last_update'], format='%d-%m-%Y %H:%M:%S', errors='coerce')
        static_aq['year'] = static_aq['last_update'].dt.year
        static_aq = static_aq.dropna(subset=['pollutant_avg'])
        
        # Aggregate pollutants by year
        pollutant_yearly = static_aq.groupby(['year', 'pollutant_id']).agg({
            'pollutant_avg': 'mean'
        }).reset_index()
        
        # Pivot pollutants
        pollutant_pivot = pollutant_yearly.pivot_table(
            index='year',
            columns='pollutant_id',
            values='pollutant_avg',
            fill_value=0
        ).reset_index()
        
        # Aggregate vehicle emissions
        vehicle_agg = vehicle_data.agg({
            'PM2.5 Emissions': 'mean',
            'NOx Emissions': 'mean',
            'CO2 Emissions': 'mean',
            'SO2 Emissions': 'mean'
        }).to_dict()
        
        # Merge processed WHO data with pollutant data
        merged_data = who_data_processed.merge(pollutant_pivot, on='year', how='left')
        
        # Add vehicle emissions as features
        for key, value in vehicle_agg.items():
            col_name = key.replace(' ', '_').lower()
            merged_data[col_name] = value
        
        # Fill any remaining missing values
        merged_data = merged_data.fillna(0)
        
        # If we have limited data, create synthetic samples
        if len(merged_data) < 100:
            print("⚠️  Warning: Limited data. Creating synthetic samples for demonstration...")
            base_data = merged_data.copy()
            numeric_cols = base_data.select_dtypes(include=np.number).columns
            base_mean = base_data[numeric_cols].mean()
            base_std = base_data[numeric_cols].std().fillna(1)
            
            synthetic_samples = []
            for i in range(200):
                new_row = base_data[numeric_cols].iloc[np.random.randint(0, len(base_data))].copy()
                new_row = new_row + np.random.randn(len(numeric_cols)) * base_std * 0.1
                
                if 'year' in numeric_cols:
                    new_row['year'] = base_data['year'].iloc[np.random.randint(0, len(base_data))]
                synthetic_samples.append(new_row)
            
            merged_data = pd.concat([merged_data, pd.DataFrame(synthetic_samples, columns=numeric_cols)], ignore_index=True)
            merged_data = merged_data.fillna(0)
            
            for col in numeric_cols:
                merged_data[col] = pd.to_numeric(merged_data[col], errors='coerce').fillna(0)
        
        # Prepare features and target
        target_col = 'val'
        feature_cols = [col for col in merged_data.columns if col not in [target_col]]
        
        X = merged_data[feature_cols]
        y = merged_data[target_col]
        
        self.feature_columns = X.columns
        
        print(f"\n📊 Prepared dataset shape: {X.shape}")
        print(f"📊 Features: {list(X.columns)}")
        print(f"📊 Target: {target_col}")
        
        return X, y, merged_data
    
    def train(self, db_path):
        print("\n🚀 Training Health Impact Model...\n")
        
        X, y, full_data = self.load_and_preprocess_data(db_path)
        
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
        
        print(f"\n✅ Model Training Complete!")
        print(f"   📈 R² Score: {self.metrics['r2']:.4f}")
        print(f"   📈 RMSE: {self.metrics['rmse']:.4f}")
        print(f"   📈 MAE: {self.metrics['mae']:.4f}")
        
        return self.metrics, full_data
    
    def predict(self, input_data):
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        # Ensure the input_data has the same feature columns
        missing_cols = set(self.feature_columns) - set(input_data.columns)
        for c in missing_cols:
            input_data[c] = 0
        input_data = input_data[self.feature_columns]
            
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
    model = HealthModel()
    metrics, data = model.train(db_path)
    model.save_model(os.path.join(os.path.dirname(__file__), 'health_model.pkl'))