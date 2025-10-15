# app/app.py
from flask import Flask, request, jsonify
from utils import load_model, preprocess_input
import traceback

app = Flask(__name__)

# Load the trained model
model = load_model('model.pkl')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if 'input' not in data:
            return jsonify({'error': 'Missing "input" field'}), 400

        # Preprocess and make prediction
        input_data = preprocess_input(data['input'])
        prediction = model.predict(input_data)

        return jsonify({'prediction': prediction.tolist()})
    except Exception as e:
        return jsonify({'error': str(e), 'trace': traceback.format_exc()}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0')