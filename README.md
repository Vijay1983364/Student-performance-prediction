# Student Performance Prediction

Streamlit dashboard with a random forest score regressor and a random forest at-risk classifier. Uses the included `data/student_learning_analytics_dataset.csv`; the origin of its risk labels is not established. The original dataset has no final exam scores, so `train.py` creates synthetic scores using a fixed formula and noise. Regression metrics measure performance against those synthetic scores, not real student outcomes. Do not use for consequential student decisions.

## macOS setup in VS Code

Open this folder in VS Code, open Terminal > New Terminal, and run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
streamlit run app.py
```

Open the URL printed in the terminal. In VS Code select `.venv` as the Python interpreter. If `python3` is missing, install Python 3.10 or newer first. The models are generated locally; retrain after changing dependencies because saved scikit-learn models are version-sensitive.

On this Mac, choose **Terminal > Run Task > Run Student Performance Dashboard** for a one-click launch using the installed Streamlit at `/opt/homebrew/bin/streamlit`. If you use another environment or machine, update the task command or use the terminal commands above.

## MySQL setup

Install and start MySQL separately, then run `mysql -u root -p < schema.sql` from this folder. Create a restricted user for the `student_performance` database. Set the connection URL before launching Streamlit:

```bash
export DATABASE_URL='mysql+pymysql://USERNAME:PASSWORD@127.0.0.1:3306/student_performance'
streamlit run app.py
```

URL-encode special characters in credentials. Do not commit credentials. The app works without MySQL, but does not persist predictions. If MySQL is configured, the form saves student name, inputs, output, model version and timestamp. Protect database access and use synthetic or consented data.

## Deployment

For Streamlit Community Cloud, publish this folder in a Git repository, set `app.py` as the entry point and use `requirements.txt`. Train models during deployment or include trusted, version-matched model artifacts. A simple deployment command on a Python host is `python train.py && streamlit run app.py --server.address 0.0.0.0 --server.port $PORT`. Supply `DATABASE_URL` through the host's secret/environment settings and provide a reachable MySQL database with `schema.sql` applied. Do not use localhost as the database host when MySQL runs on another machine. Network access, TLS and hosting costs depend on your provider.

## Evaluation

The pipeline uses a fixed stratified 80/20 split. The dashboard shows MAE, RMSE and R² for regression and accuracy, precision, recall, F1, ROC AUC and a confusion matrix for classification. These are held-out metrics on this dataset, not evidence of generalization to real institutions. Do not load model files from untrusted sources.
