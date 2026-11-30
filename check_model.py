
import joblib

# Load trained model
model = joblib.load("models/random_forest_model.pkl")

# Load selected threshold
threshold = joblib.load("models/best_threshold.pkl")

# Display model information
print("MODEL LOADED SUCCESSFULLY")

print("\nModel Type:")
print(type(model))

print("\nSelected Threshold:")
print(threshold)

# Check model features
print("\nNumber of Features:")
print(model.n_features_in_)

print("\nFeature Names:")
print(model.feature_names_in_)

# Check pipeline steps if available
if hasattr(model, "named_steps"):
    print("\nPipeline Steps:")
    print(model.named_steps.keys())
