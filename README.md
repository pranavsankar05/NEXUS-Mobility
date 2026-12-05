# NEXUS Mobility

## Run the planner API

Install the project dependencies and start the FastAPI app:

```bash
python -m pip install -r requirements.txt
uvicorn api.app:app --reload
```

## View the Mesa simulation in Streamlit

The standalone Streamlit app uses the South Bengaluru corridor, existing route planner,
seeded Mesa journey model, and scenario event injection:

```bash
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```
https://github.com/pranavsankar05/NEXUS-Mobility
