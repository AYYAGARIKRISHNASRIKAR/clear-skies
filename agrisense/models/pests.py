import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

class PestDiseaseDetector:
    def __init__(self):
        self.model = GradientBoostingClassifier(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.is_trained = False
        self.categories = ['Healthy','Aphid_Infestation','Fungal_Disease','Bacterial_Blight',
                           'Viral_Disease','Nutrient_Deficiency','Pest_Damage','Heat_Stress']

    def generate_training_data(self, n_samples: int = 1500):
        X = np.random.rand(n_samples, 8)
        X[:, 0] = X[:, 0] * 25 + 15     # temperature
        X[:, 1] = X[:, 1] * 50 + 30     # humidity
        X[:, 2] = X[:, 2] * 0.4         # leaf color variance
        X[:, 3] = X[:, 3] * 3.0         # growth rate
        X[:, 4] = X[:, 4] * 70 + 10     # soil moisture
        X[:, 5] = X[:, 5] * 21          # days since rain
        X[:, 6] = X[:, 6] * 0.5 + 0.2   # ndvi
        X[:, 7] = X[:, 7] * 100         # pest trap count
        y = np.zeros(n_samples, dtype=int)
        for i in range(n_samples):
            temp, humid, color_var, growth, moisture, rain_days, ndvi, pests = X[i]
            if pests > 60: y[i] = 6
            elif pests > 30 and humid > 70: y[i] = 1
            elif temp > 35 and humid < 40: y[i] = 7
            elif humid > 75 and temp > 20 and rain_days < 3: y[i] = 2
            elif color_var > 0.25: y[i] = 3
            elif ndvi < 0.3: y[i] = 4
            elif growth < 1.0: y[i] = 5
            else: y[i] = 0
        return X, y

    def train_model(self):
        X, y = self.generate_training_data()
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        X_train_s = self.scaler.fit_transform(X_train)
        X_test_s = self.scaler.transform(X_test)
        self.model.fit(X_train_s, y_train)
        y_pred = self.model.predict(X_test_s)
        acc = accuracy_score(y_test, y_pred)
        self.is_trained = True
        return True, f"Accuracy: {acc:.3f}"

    def analyze_field_condition(self, field_data: dict):
        if not self.is_trained:
            return {'error': 'Model not trained yet'}
        import numpy as np
        features = np.array([[
            field_data.get('temperature', 25), field_data.get('humidity', 65),
            field_data.get('leaf_color_variance', 0.1), field_data.get('growth_rate', 1.5),
            field_data.get('soil_moisture', 45), field_data.get('days_since_rain', 3),
            field_data.get('ndvi_value', 0.6), field_data.get('pest_trap_count', 10)
        ]], dtype=float)
        Xs = self.scaler.transform(features)
        pred = int(self.model.predict(Xs)[0])
        probs = self.model.predict_proba(Xs)[0]
        condition = self.categories[pred]
        confidence = float(probs.max())
        return {
            'detected_condition': condition,
            'confidence_score': round(confidence, 3),
            'risk_level': self._risk(condition, confidence),
            'treatment_recommendations': self._treat(condition),
            'monitoring_schedule': self._monitor(condition),
            'economic_impact': self._econ(condition),
        }

    def _risk(self, condition, confidence):
        if condition in ['Viral_Disease', 'Bacterial_Blight']: return 'Very High'
        if condition in ['Fungal_Disease', 'Pest_Damage']: return 'High'
        if condition in ['Aphid_Infestation', 'Heat_Stress']: return 'Medium'
        return 'Low'

    def _treat(self, condition):
        T = {
            'Healthy':['Continue monitoring','Maintain current practices'],
            'Aphid_Infestation':['Neem oil spray','Beneficial insects','Yellow sticky traps'],
            'Fungal_Disease':['Fungicide application','Improve air circulation','Remove infected parts'],
            'Bacterial_Blight':['Copper bactericide','Remove infected plants','Improve drainage'],
            'Viral_Disease':['Remove infected plants','Control vectors','Use resistant varieties'],
            'Nutrient_Deficiency':['Soil testing','Balanced fertilization','Foliar feeding'],
            'Pest_Damage':['Identify pest','Targeted pesticide','Biological control'],
            'Heat_Stress':['Increase irrigation','Shade provision','Mulching']
        }
        return T.get(condition, ['Consult expert'])

    def _monitor(self, condition):
        if condition in ['Viral_Disease','Bacterial_Blight']:
            return {'frequency':'Daily','duration':'4 weeks','focus':'Disease spread monitoring'}
        if condition in ['Fungal_Disease','Pest_Damage']:
            return {'frequency':'Every 2 days','duration':'3 weeks','focus':'Treatment effectiveness'}
        return {'frequency':'Weekly','duration':'2 weeks','focus':'General health monitoring'}

    def _econ(self, condition):
        rates = {
            'Healthy':0.0,'Aphid_Infestation':0.15,'Fungal_Disease':0.25,'Bacterial_Blight':0.35,
            'Viral_Disease':0.50,'Nutrient_Deficiency':0.20,'Pest_Damage':0.30,'Heat_Stress':0.18
        }
        loss = rates.get(condition, 0.2)
        return {
            'potential_yield_loss_percentage': round(loss*100,1),
            'estimated_loss_per_hectare_usd': round(2000*loss, 2),
            'treatment_cost_estimate_usd': round(50 + loss*100, 2),
        }
