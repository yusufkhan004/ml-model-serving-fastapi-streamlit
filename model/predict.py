import pandas as pd
import pickle


with open('model/_insurance_premium_prediction.pkl', 'rb') as f:
    model = pickle.load(f)

# ML FLOW
MODEL_VERSION = '1.0.0'

#get class labels from model(important for matching probabilities to class names)
class_labels = model.classes_.tolist()

def predict_output(user_input: dict):

    df = pd.DataFrame([user_input])

    # Predict the class
    predicted_class = model.predict(df)[0]

    #get the probabilities for all classes
    probabilities = model.predict_proba(df)[0]
    confidence = max(probabilities)

    #Create mapping: [class_name: probabilty]
    class_probs = dict(zip(class_labels, map(lambda p: round(p,4), probabilities)))

    return {
        "predicted_category": predicted_class,
        "confidence":round(confidence, 4),
        "class_probabilities": class_probs
    }


# def predict_output(user_input: dict):

#     input_df = pd.DataFrame([user_input])
#     output = model.predict(input_df)[0]
#     return output

