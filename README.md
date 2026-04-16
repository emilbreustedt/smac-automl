# SMAC AutoML — Random Forest Optimizer

A web application that uses [SMAC3](https://github.com/automl/SMAC3) to optimize the hyperparameters of a Random Forest classifier on a user-provided tabular dataset. The optimization runs in the background while the UI updates in real time. [HyperSHAP](https://github.com/automl/HyperSHAP) is applied at intermediate checkpoints to explain which hyperparameters matter most according to the surrogate model.

## Features

- Upload any tabular CSV dataset (last column is treated as the target)
- Choose an optimization metric: Accuracy, Balanced Accuracy, F1 (weighted), or F1 (macro)
- Live progress bar and performance chart showing per-trial and cumulative best scores
- Stop the optimization early at any point
- Expandable trial history table with CSV download
- HyperSHAP tunability bar chart that refreshes as more trials complete
- Download the best found configuration as JSON or CSV

## Installation

Requires Python 3.12 or later.

```bash
python3.12 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Usage

```bash
streamlit run app.py
```

Open the URL printed by Streamlit (usually `http://localhost:8501`), upload a CSV file, select a metric and number of trials in the sidebar, then click **Run Optimization**.

### Dataset format

- All columns except the last are treated as features.
- The last column is the classification target.
- Categorical feature columns are label-encoded automatically.
- Missing values are imputed with column medians before training.

## Design decisions

**Framework — Streamlit**
Streamlit's reactive model and `st.session_state` make it straightforward to build a live dashboard over a long-running background task. The optimization runs in a daemon thread; the main thread polls shared state and calls `st.rerun()` roughly every 0.8 seconds to refresh the UI.

**SMAC facade — HyperparameterOptimizationFacade**
`HyperparameterOptimizationFacade` uses a Random Forest surrogate internally and is the recommended choice for mixed numeric/categorical hyperparameter spaces of moderate dimensionality. The target function performs 5-fold cross-validation and returns `1 − score` as the cost to be minimized.

**Hyperparameter search space**
Six hyperparameters of `sklearn.RandomForestClassifier` are tuned: `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`, and `criterion`. This covers the main sources of variance while keeping the search tractable for short interactive runs.

**HyperSHAP integration**
A `DataBasedSurrogateModel` is constructed from the current SMAC run history and passed to an `ExplanationTask`. `HyperSHAP.tunability()` computes first-order Shapley values that quantify how much tuning each hyperparameter contributes to performance improvement relative to a random baseline. The analysis is triggered after at least 8 trials and re-run every 10 additional trials, giving an evolving view of importance as the optimizer explores the space.

**Thread safety**
`OptimizationState` uses a single `threading.Lock` to protect all shared mutable fields. The SMAC object reference is written inside the lock before `optimize()` is called so the main thread can safely read partial run history during the run. A `stop_requested` flag allows the UI to signal an early stop; the optimization callback checks this flag and marks the run as finished so Streamlit stops polling.

---

## Task specification

*Original task description (German):*

**PROGRAMMIERAUFGABE: SMAC-basierte AutoML-Webanwendung**

**Zielsetzung**

Entwickeln Sie eine Webanwendung, die SMAC (https://github.com/automl/SMAC3) verwendet, um einen Random-Forest-Klassifikator auf einem vom Nutzer hochgeladenen tabellarischen Datensatz und einer vom Nutzer gewählten Leistungsmetrik zu optimieren. Die Anwendung soll schrittweise Einblicke in den Optimierungsprozess bieten sowie Interpretierbarkeit über HyperSHAP (https://github.com/automl/HyperSHAP) ermöglichen.

**Anforderungen**

1. Repository-Setup
- Erstellen Sie ein öffentliches GitHub-Repository für Ihre Lösung.
- Fügen Sie eine aussagekräftige README-Datei mit Installationsanleitung, Abhängigkeiten und einer kurzen Beschreibung Ihrer Designentscheidungen hinzu.

2. Datensatz-Upload
- Die Anwendung muss es Nutzern ermöglichen, einen tabellarischen Datensatz hochzuladen (z. B. im CSV-Format). Der Einfachheit halber können Sie davon ausgehen, dass die letzte Spalte der CSV-Datei die Zielspalte ist.

3. Hyperparameter-Optimierung mit SMAC
- Verwenden Sie SMAC, um die Hyperparameter eines Random-Forest-Klassifikators auf dem hochgeladenen Datensatz zu optimieren.
- Der Nutzer soll den Optimierungsprozess Schritt für Schritt (iterationsweise oder in sinnvollen Abschnitten) nachvollziehen können, wobei relevante Metriken (z. B. aktuelle beste Performance, Anzahl der Evaluierungen) bei jedem Schritt angezeigt werden.

4. Erklärbarkeit des Surrogatmodells mit HyperSHAP
- Verwenden Sie HyperSHAP an Zwischenschritten der Optimierung, um das Surrogatmodell von SMAC zu erklären.
- Stellen Sie die HyperSHAP-Erklärungen klar und verständlich in der Benutzeroberfläche dar (z. B. Feature-Importance-Plots, SHAP-Wert-Visualisierungen).

5. Allgemein
- Die Anwendung soll funktionsfähig und lokal ausführbar sein.
- Sie können Ihr bevorzugtes Web-Framework frei wählen (z. B. Streamlit, Gradio, FastAPI + Frontend, Dash, etc.).
