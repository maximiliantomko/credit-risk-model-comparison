# Reliability of Machine-Learning Model Selection for Credit Default Prediction

**Author:** Maximilián Tomko  
**Course:** Advanced Data Analytics, HEC Lausanne, University of Lausanne — Autumn 2026

## Research paper and presentation

- [Research paper (PDF)](ADA_Project_M_Tomko.pdf)
- [Recorded presentation](https://drive.google.com/file/d/1LLgWdC7n_7ss0Wu_TCknm6pbr_HoizyU/view?usp=sharing)

## Project overview

This individual semester project investigates how sampling variability, training and validation sample sizes, and the choice of evaluation metric affect the reliability of machine-learning model selection for credit default prediction. It also examines whether differences in model selection translate into differences in loan portfolio composition and realized financial performance.

Logistic Regression, Histogram-Based Gradient Boosting and a Multilayer Perceptron (MLP) are compared using ROC-AUC and the Brier score. The analysis consists of a repeated model-selection experiment, a temporal robustness experiment and a retrospective fixed-capital portfolio analysis.

The main finding is that improvements in predictive performance do not necessarily imply more reliable model selection. Larger validation samples reduce the average performance losses from suboptimal selection more consistently than larger training samples. Different model choices can also lead to different portfolios without large differences in cumulative cash returns.


## Requirements and installation

The project was developed using Python **3.12.10**, Jupyter notebooks and VS Code on Windows. The main dependencies are pandas, Polars, NumPy, scikit-learn, joblib, threadpoolctl, Matplotlib, Jinja2 and the Kaggle CLI. The exact installed package versions are listed in `requirements.txt`.

From the repository root, create a virtual environment and install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On Linux or macOS, use `source .venv/bin/activate` instead of the PowerShell activation command.

Open the repository in VS Code (with its Python and Jupyter extensions) or another Jupyter-compatible environment. Select the Python interpreter in `.venv` as the notebook kernel. Run each notebook from the repository root or the `notebooks/` directory, using a freshly restarted kernel and **Run All**. JupyterLab is an optional alternative interface; no GPU software or local LaTeX installation is required to generate the results.

## Data source and licence

The original data are obtained from Kaggle:

- Dataset: [Lending Club 2007–2020Q3](https://www.kaggle.com/datasets/ethon0426/lending-club-20072020q1)
- Kaggle dataset identifier: `ethon0426/lending-club-20072020q1`
- Required file: `Loan_status_2007-2020Q3.gzip`
- Dataset licence: **[INSERT EXACT LICENCE SHOWN ON THE KAGGLE DATASET PAGE]**. The dataset is governed by its own licence and applicable source terms, not by this repository's MIT software licence.

The raw and processed loan-level datasets are not included in the repository because of their size. The first notebook contains the code to download and prepare the data. A Kaggle account and internet access are required for automatic downloading. Configure Kaggle authentication following the [Kaggle CLI instructions](https://github.com/Kaggle/kaggle-cli), if required. Do not commit credentials or tokens to GitHub.

Run `notebooks/01_data_preparation.ipynb` to download the dataset automatically. Alternatively, download the file from the linked Kaggle page, extract the outer download archive if necessary, and place the file at:

```text
data/raw/Loan_status_2007-2020Q3.gzip
```

The copy used in this project is a plain CSV despite its `.gzip` filename. Do not attempt to gzip-decompress that file based solely on its extension. Retain the filename expected by the notebooks.

The data preparation notebook creates the processed datasets and descriptive statistics. Only 36-month loans with final status `Fully Paid` or `Charged Off` are retained in the following cohorts:

| Cohort | Loan origination period | Observations | Default rate |
| --- | --- | ---: | ---: |
| Training | Jan 2010 – Mar 2013 | 84,025 | 12.51% |
| Validation | Apr 2013 – Jun 2013 | 23,136 | 12.84% |
| Testing | Jan 2017 – Mar 2017 | 71,867 | 14.24% |

Twenty predictors (15 numerical and five categorical) are used. Missing-value imputation, one-hot encoding and standardization are determined using the sampled training data. Post-origination outcomes are excluded from model predictors. The chronological split approximates historical model selection; contractual maturity alone does not establish the date on which every final outcome was known.

## Repository structure

```text
credit-risk-model-comparison/
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_preliminary_experiments.ipynb
│   ├── 03_model_training.ipynb
│   ├── 04_model_evaluation.ipynb
│   ├── 05_portfolio_analysis.ipynb
│   └── 06_figures_and_tables.ipynb
├── src/
│   ├── functions.py
│   └── appendix_tables.py
├── data/                       # Created locally
│   ├── raw/
│   └── processed/
├── results/                    # Generated analysis outputs
│   ├── preliminary_experiments/
│   ├── simulation_simple/
│   ├── temporal_robustness_simple/
│   ├── model_evaluation/
│   ├── portfolio_analysis/
│   ├── figures/
│   ├── tables/
│   └── appendix/
├── ADA_Project_M_Tomko.pdf
├── requirements.txt
├── LICENSE
└── README.md
```

The presentation recording or its viewing link is also provided with the submission. `src/functions.py` contains shared preprocessing, model estimation, scoring and model-selection functions. `src/appendix_tables.py` generates the supplementary LaTeX tables and is called by the final notebook.

## Reproducing the results

Run the notebooks in the following order. Each stage can be run separately once its required inputs exist.

| Notebook | Purpose | Main outputs |
| --- | --- | --- |
| `01_data_preparation.ipynb` | Download, inspect, clean and split the dataset. | `data/processed/train.csv`, `validation.csv`, `test.csv` and descriptive statistics |
| `02_preliminary_experiments.ipynb` | Compare preliminary models and benchmark parallel workers. | `results/preliminary_experiments/` |
| `03_model_training.ipynb` | Estimate candidate models, perform repeated model selection and evaluate temporal robustness. | Selection CSVs in `results/simulation_simple/` and `results/temporal_robustness_simple/`; saved test predictions in `results/simulation_simple/draws/` |
| `04_model_evaluation.ipynb` | Calculate selection frequencies, predictive performance, error rates, regret, paired comparisons and temporal summaries. | `results/model_evaluation/` |
| `05_portfolio_analysis.ipynb` | Match test loans with realized payments and construct fixed-capital portfolios. | `results/portfolio_analysis/` |
| `06_figures_and_tables.ipynb` | Generate the main figures, financial table and appendix tables. | `results/figures/`, `results/tables/`, `results/appendix/` |

### Full experiment settings

The paper reports the following settings:

- Training sample sizes: 5,000, 20,000 and 60,000.
- Main experiment: 200 repetitions per training size; validation samples of 1,000, 5,000 and 20,000 loans, plus a fixed sample of 5,000 loans.
- Temporal experiment: 60 repetitions per training size; validation samples of 1,000, 5,000 and 10,000 loans; a separate 10,000-loan 2013 evaluation subset and the 2017 test cohort.
- Candidate models per training sample: 8 logistic regression, 36 boosting and 120 MLP configurations (24 MLP training trajectories, each evaluated at five epoch checkpoints).
- Selection metrics: ROC-AUC and Brier score.
- Portfolio budgets: 20% and 50% of total funded principal in the testing cohort.
- Base random seed: 42; eight parallel workers for model estimation.

Before running the full experiment, check that `03_model_training.ipynb` sets `repetitions = 200` in the main section and `repetitions = 60` in the temporal section. The 20-repetition temporal setting used for the earlier verification run is not the full paper experiment. In `04_model_evaluation.ipynb`, the temporal input path for newly generated results must be `results/temporal_robustness_simple/selection_results.csv`.

The original full temporal results, if retained separately under `results/temporal_robustness/`, contain the 60 repetitions used in the paper. Do not overwrite or replace them with the 20-repetition verification output. For reproducing the paper from scratch, use the full 60-repetition notebook configuration and its corresponding generated results.

Expected output counts provide basic completeness checks:

| Output | Expected count |
| --- | ---: |
| Main selection results | 4,800 rows |
| Main prediction CSVs | 600 files |
| Temporal selection results (60 repetitions) | 2,160 rows |
| Portfolio results | 28,800 rows |
| Portfolio comparisons | 9,600 rows |

The simplified main experiment and the first 20 temporal repetitions were compared with the original implementation's saved numerical results, excluding runtime and additional metadata columns. The comparisons passed within a numerical tolerance of `1e-8`. The statistical evaluation and portfolio notebooks also ran successfully using the simplified main results. Computation times may differ across executions, and small numerical differences may arise across operating systems or package versions.

### Reproducing figures and tables

After the evaluation and portfolio outputs have been generated, run the final notebook. No further model training is required for this stage. It produces:

- `results/figures/selection_reliability.pdf`
- `results/figures/temporal_robustness.pdf`
- `results/tables/portfolio_performance.tex`
- `results/appendix/appendix.tex` and the 13 supplementary table files.

For rebuilding the paper in Overleaf, copy the two PDF figures into the paper's `figures/` folder, the main LaTeX table into `tables/`, and the generated appendix files into `appendix/`. The appendix is included via `\input{appendix/appendix.tex}`. The SIAM template uses `graphicx`, `booktabs` and `longtable` for these outputs.

## Computing resources and approximate running times

The experiments were executed on a personal Windows laptop with an AMD Ryzen AI 7 350 processor, 32 GB RAM and an NVIDIA GeForce RTX 5060 Laptop GPU. Model training uses the CPU only; the GPU is not required. Joblib parallelizes model estimation using eight workers, with internal numerical-library threads limited to avoid oversubscription. No paid cloud computing or proprietary software is required for the code.

| Stage | Approximate duration |
| --- | --- |
| Data download and preparation | Several minutes, depending on connection and disk speed |
| Preliminary experiments | A few minutes |
| Main experiment (200 repetitions) | About 6–8 hours on the development laptop; original run took approximately 358 minutes |
| Temporal robustness (60 repetitions) | Approximately 2 hours (planning estimate; depends on hardware) |
| Statistical evaluation | Seconds to a few minutes |
| Portfolio analysis | Several minutes or longer, depending on disk speed and prediction-file format |
| Figures and tables | Seconds to a few minutes |

Allow approximately 8–10 hours for the full workflow on comparable hardware, potentially longer on a smaller workspace. These are approximate timings rather than guarantees. The number of parallel workers (`n_jobs`) can be reduced if memory or CPU availability is limited; this does not change the experimental sample sizes or model grids. The simplified implementation writes potentially large prediction CSVs and does not automatically resume interrupted runs. Allow at least 25 GB of free disk space as a conservative starting estimate, and check available storage before launching the full experiments. Do not use reduced repetition counts to report full-paper results.

Once the experiment outputs exist, the evaluation, financial and visualization stages can be rerun independently without retraining. Compact saved result tables and final figures should be retained with the submitted research outputs, particularly if reproducing the full computation in the course workspace is impractical. The raw data and large generated prediction files can be regenerated with the supplied code.

## AI assistance and code attribution

ChatGPT (OpenAI) was used to assist with parallelization, code development and debugging, methodological discussions, literature identification, figure and table generation, reproducibility checks, and refinement of the paper's wording. The author reviewed the suggestions, executed the experiments and is responsible for the submitted code and results. The paper's appendix contains the declaration of AI assistance; source-code comments identify assisted or reused code where applicable.

## Licence

The repository's software is distributed under the MIT licence (see [LICENSE](LICENSE)). The external LendingClub dataset is subject to its own licence and source terms, as described above.
