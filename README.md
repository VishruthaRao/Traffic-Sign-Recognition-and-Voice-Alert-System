# Traffic Sign Board Recognition and Voice Alert System

A Flask web application that classifies traffic-sign images into the **43 GTSRB classes** using a Convolutional Neural Network (CNN), then speaks the predicted label using browser text-to-speech.

This recreation follows the supplied 2023 MCA project report: Python, Flask, CNN, 30×30 RGB input images, and the German Traffic Sign Recognition Benchmark (GTSRB). The report describes 43 classes and approximately 51,900 images. The original report's code refers to a MySQL login and a model file; this recreated version uses SQLite for simpler local setup and stores the trained model at `models/traffic_sign.keras`.

## Features

- User registration and login (passwords are hashed)
- Upload traffic-sign images
- CNN prediction for 43 sign categories
- Prediction confidence display
- Voice alert using browser speech synthesis
- Separate model-training script

## Technology stack

Python · Flask · TensorFlow/Keras · NumPy · Pillow · scikit-learn · SQLite · Bootstrap

## Setup (Windows)

1. Install Python 3.10 or 3.11 (TensorFlow compatibility varies by Python version).
2. Open this project folder in Command Prompt or VS Code.
3. Create and activate a virtual environment:

   ```bash
   py -3.11 -m venv .venv
   .venv\Scripts\activate
   ```

4. Install packages:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

5. Start the web application:

   ```bash
   python app.py
   ```

6. Open `http://127.0.0.1:5000`, register, and log in.

## Train the CNN model

The model is not included in this repository because trained model files are large. Download the **GTSRB training dataset** from an official or trusted dataset source. Extract it so that the folders look like this:

```text
data/
└── Train/
    ├── 0/
    ├── 1/
    ├── 2/
    ├── ...
    └── 42/
```

Then run:

```bash
python train_model.py
```

The script resizes images to 30×30 RGB, splits the data into training and validation sets, trains a CNN for up to 20 epochs, evaluates it, and saves `models/traffic_sign.keras`. Restart the Flask app and upload a sign image.

**Important:** Prediction requires a trained model. If the model file is absent, the application displays a clear message explaining that training is required. Do not claim an accuracy value until you have trained and evaluated the model on your dataset.

## Project structure

```text
traffic-sign-recognition/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── .gitignore
├── models/
│   └── .gitkeep
├── data/                 # Add GTSRB training folders here; not committed
├── static/
│   └── uploads/
│       └── .gitkeep
└── templates/
    ├── base.html
    ├── login.html
    ├── register.html
    ├── home.html
    └── result.html
```

## Notes

- This is an academic prototype, not a certified driver-assistance or vehicle-safety product.
- Recognition quality depends on the training data, lighting, image quality, and camera angle.
- Voice output uses the browser's speech synthesis API; it may require user interaction and depends on browser/device voice support.
- For deployment, set a strong `SECRET_KEY`, use HTTPS, configure secure cookies, and add production-grade server settings.

## Project basis

Recreated with reference to the user's 2023 report, *Traffic Sign Board Recognition and Voice Alert System*, especially Chapter 3 (requirements), Chapter 5 (implementation, pp. 32–43), and Chapter 7 (GTSRB dataset, pp. 47–49).
