import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import os
import pickle
import warnings
warnings.filterwarnings('ignore')

class TransportationModel:
    def __init__(self):
        self.model = None
        self.feature_columns = None
        self.label_encoders = {}
        self.metrics = {}
        
    def load_and_preprocess_data(self, db_path):
        print("\n📁 Loading Transportation & Emissions datasets...")
        
        # Load vehicle emissions
        vehicle_data = pd.read_csv(os.path.join(db_path, 'vehicle_emission_dataset.csv'))
        print(f"✓ Loaded vehicle_emission_dataset.csv: {vehicle_data.shape}")
        print(f"  Columns: {list(vehicle_data.columns)}")
        
        # Load static AQ to correlate with vehicle emissions
        static_aq = pd.read_csv(os.path.join(db_path, 'static_aq.csv'))
        print(f"✓ Loaded static_aq.csv: {static_aq.shape}")
        
        # Clean vehicle data
        vehicle_data = vehicle_data.dropna()
        
        # Verify expected columns exist
        expected_categorical = ['Vehicle Type', 'Fuel Type', 'Road Type', 'Traffic Conditions']
        expected_numerical = ['Engine Size', 'Age of Vehicle', 'Mileage', 'Speed', 'Acceleration',
                            'Temperature', 'Humidity', 'Wind Speed', 'Air Pressure',
                            'PM2.5 Emissions', 'NOx Emissions', 'CO2 Emissions']
        
        # Check which columns exist
        existing_categorical = [col for col in expected_categorical if col in vehicle_data.columns]
        existing_numerical = [col for col in expected_numerical if col in vehicle_data.columns]
        
        print(f"  Found categorical columns: {existing_categorical}")
        print(f"  Found numerical columns: {existing_numerical}")
        
        # Encode categorical variables
        for col in existing_categorical:
            le = LabelEncoder()
            vehicle_data[f'{col}_encoded'] = le.fit_transform(vehicle_data[col].astype(str))
            self.label_encoders[col] = le
        
        # Create emission level categories if not exists
        if 'Emission Level' not in vehicle_data.columns:
            if 'PM2.5 Emissions' in vehicle_data.columns:
                # Create emission levels based on PM2.5
                vehicle_data['Emission Level'] = pd.cut(
                    vehicle_data['PM2.5 Emissions'],
                    bins=[0, 50, 100, 200, float('inf')],
                    labels=['Low', 'Medium', 'High', 'Very High']
                )
            else:
                # Fallback: create based on CO2
                vehicle_data['Emission Level'] = pd.cut(
                    vehicle_data['CO2 Emissions'],
                    bins=[0, 150, 250, 400, float('inf')],
                    labels=['Low', 'Medium', 'High', 'Very High']
                )
        
        # Encode target
        le_target = LabelEncoder()
        vehicle_data['Emission_Level_encoded'] = le_target.fit_transform(vehicle_data['Emission Level'].astype(str))
        self.label_encoders['Emission Level'] = le_target
        
        # Select features - build list dynamically
        feature_cols = []
        
        # Add numerical features
        for col in existing_numerical:
            if col in vehicle_data.columns:
                feature_cols.append(col)
        
        # Add encoded categorical features
        for col in existing_categorical:
            encoded_col = f'{col}_encoded'
            if encoded_col in vehicle_data.columns:
                feature_cols.append(encoded_col)
        
        # Ensure we have at least some features
        if len(feature_cols) == 0:
            raise ValueError("No valid features found in vehicle dataset")
        
        X = vehicle_data[feature_cols]
        y = vehicle_data['Emission_Level_encoded']
        
        print(f"\n📊 Prepared dataset shape: {X.shape}")
        print(f"📊 Features: {list(X.columns)}")
        print(f"📊 Target classes: {list(le_target.classes_)}")
        
        return X, y, vehicle_data
    
    def train(self, db_path):
        print("\n🚀 Training Transportation & Mobility Model...\n")
        
        X, y, full_data = self.load_and_preprocess_data(db_path)
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        self.model = GradientBoostingClassifier(n_estimators=100, random_state=42)
        self.model.fit(X_train, y_train)
        self.feature_columns = X.columns
        
        y_pred = self.model.predict(X_test)
        
        self.metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred, average='weighted'),
            'classification_report': classification_report(y_test, y_pred, target_names=self.label_encoders['Emission Level'].classes_),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
        }
        
        print(f"\n✅ Model Training Complete!")
        print(f"   📈 Accuracy: {self.metrics['accuracy']:.4f}")
        print(f"   📈 F1 Score: {self.metrics['f1_score']:.4f}")
        print(f"\n{self.metrics['classification_report']}")
        
        return self.metrics, full_data
    
    def predict(self, input_data):
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        return self.model.predict(input_data)
    
    def save_model(self, path):
        with open(path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'features': self.feature_columns,
                'label_encoders': self.label_encoders,
                'metrics': self.metrics
            }, f)
        print(f"✅ Model saved to {path}")
    
    def load_model(self, path):
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.feature_columns = data['features']
            self.label_encoders = data['label_encoders']
            self.metrics = data['metrics']
        print(f"✅ Model loaded from {path}")

if __name__ == "__main__":
    db_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'db')
    model = TransportationModel()
    metrics, data = model.train(db_path)
    model.save_model(os.path.join(os.path.dirname(__file__), 'transportation_model.pkl'))