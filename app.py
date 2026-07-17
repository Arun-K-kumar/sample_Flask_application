import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from flask import Flask, jsonify, request, render_template
import torch
import torch.nn as nn

app = Flask(__name__)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
        nn.Linear(1,12), nn.Tanh(), 
        nn.Linear(12,20), nn.Tanh(), 
        nn.Linear(20,30), nn.Tanh(),
        nn.Linear(30,1)
        )

    def forward(self, x):
        return self.layers(x)

def predict(input_data):
    model.eval()
    with torch.no_grad():
        input_tensor = torch.tensor(input_data, dtype=torch.float32).unsqueeze(1)
        output_tensor = model(input_tensor)
        return output_tensor.squeeze(1).numpy().tolist()
model = Model()
model.load_state_dict(torch.load('sin_curve.pth'))

@app.route("/", methods=['GET'])
def index():
    return render_template('index.html')

@app.route("/submit", methods=["POST"])
def process_data():
    data = request.get_json()

    value = float(data["name"])

    prediction = predict([value])

    return jsonify({
        "prediction": prediction
    })

if __name__ == '__main__':
    app.run(debug=True)