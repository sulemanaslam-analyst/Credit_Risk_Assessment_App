
import joblib

model = joblib.load("models/random_forest_model.pkl")

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

print("PREPROCESSOR:")
print(preprocessor)

print("\nCLASSIFIER:")
print(classifier)

print("\nTRANSFORMED FEATURE NAMES:")
print(preprocessor.get_feature_names_out())

print("\nMODEL CLASSES:")
print(classifier.classes_)
