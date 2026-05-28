# Flask backend (flaskbackend)

Quick run instructions (development):

1. Create and activate a virtualenv (Windows PowerShell):

```powershell
python -m venv flaskbackend\venv
flaskbackend\venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
python -m pip install -r flaskbackend\requirements.txt
```

3. Run the API:

```powershell
python flaskbackend\app.py
```

API endpoints:
- `GET /api/hello` — returns a sample JSON message
- `POST /api/echo` — echoes JSON body

To serve the Angular production build from Flask, run `ng build --prod` in the `ui` folder and ensure the output is in `ui/dist/ui`.
