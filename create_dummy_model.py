import pickle
import numpy as np

class DummyModel:
    def predict(self, X):
        return np.array(['A'])
        
    def predict_proba(self, X):
        return np.array([[1.0]])

# Save the trained model
with open('model.p', 'wb') as f:
    pickle.dump({'model': DummyModel()}, f)
