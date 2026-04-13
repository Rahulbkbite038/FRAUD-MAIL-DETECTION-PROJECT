# Fraud Email Detection System

This is a Flask-based fraud email detection web app with a simple frontend and a machine learning backend.

## Project Structure

- `app.py` - Flask application and API endpoints
- `templates/index.html` - frontend landing page
- `static/script.js` - frontend JavaScript
- `static/style.css` - frontend styling
- `requirements.txt` - Python dependencies
- `Dockerfile` - container deployment config
- `Procfile` - deployment command for Heroku-like platforms
- `models/` - saved model assets generated at runtime

## Local Setup

1. Create a Python virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. Run the app locally:
   ```powershell
   python app.py
   ```
4. Open the browser at `http://localhost:5000`

## Deployment

### Docker

Build and run the container:
```powershell
docker build -t fraud-email-detector .
docker run -p 5000:5000 fraud-email-detector
```

### Heroku / Similar

1. Install the Heroku CLI.
2. Deploy with Git and Heroku using `Procfile`.
3. The app will start with `gunicorn app:app`.

## Notes

- The app saves its model to `models/fraud_detector_model.pkl` and `models/vectorizer.pkl` if not already present.
- The frontend now uses relative API paths (`/api`) so it works correctly when deployed behind the same host.
