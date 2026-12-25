
from pathlib import Path
import json
import pandas as pd

from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
REPORT_DIR = ROOT / "reports"

COMPARISON_FILE = OUTPUT_DIR / "model_comparison.csv"
METADATA_FILE = OUTPUT_DIR / "training_metadata.json"
CHART_FILE = ROOT / "scorer_results" / "candidate_december.png"
PREDICTIONS_FILE = ROOT / "validation_predictions.csv"
DECEMBER_FILE = ROOT / "data" / "december_chart_inputs.csv"

REPORT_DIR.mkdir(exist_ok=True)

for path in [
    COMPARISON_FILE, METADATA_FILE, CHART_FILE,
    PREDICTIONS_FILE, DECEMBER_FILE
]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

comparison = pd.read_csv(COMPARISON_FILE)
metadata = json.loads(METADATA_FILE.read_text(encoding="utf-8"))
validation_predictions = pd.read_csv(PREDICTIONS_FILE)
december = pd.read_csv(DECEMBER_FILE)

doc = Document()

# Page and typography
section = doc.sections[0]
section.top_margin = Inches(0.7)
section.bottom_margin = Inches(0.7)
section.left_margin = Inches(0.8)
section.right_margin = Inches(0.8)

styles = doc.styles
styles["Normal"].font.name = "Arial"
styles["Normal"].font.size = Pt(9)
styles["Title"].font.name = "Arial"
styles["Title"].font.size = Pt(23)
for style_name in ["Heading 1", "Heading 2"]:
    styles[style_name].font.name = "Arial"

def add_table(headers, rows):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Light Shading Accent 1"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for cell, value in zip(table.rows[0].cells, headers):
        cell.text = str(value)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER

    for row in rows:
        cells = table.add_row().cells
        for cell, value in zip(cells, row):
            cell.text = str(value)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER

    doc.add_paragraph()

def add_bullet(text):
    doc.add_paragraph(text, style="List Bullet")

# Title
title = doc.add_heading("Freight Rate Prediction Challenge", 0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER

subtitle = doc.add_paragraph(
    "Machine Learning Assessment — Methodology and Results"
)
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_paragraph(
    "This report describes the exploratory analysis, data preparation, "
    "feature engineering, model evaluation, final prediction generation, "
    "and scorer verification performed for the freight rate prediction task."
)

# 1. Objective
doc.add_heading("1. Objective", level=1)
doc.add_paragraph(
    "The objective was to train a regression model using the labeled "
    "development dataset, evaluate candidate models using a chronological "
    "holdout, and generate predictions for all 12,000 unlabeled validation "
    "loads. A separate set of 31 fixed December 2025 inputs was also "
    "scored to produce the required December prediction chart."
)

# 2. Dataset
doc.add_heading("2. Dataset Overview", level=1)
add_table(
    ["Dataset", "Records", "Purpose"],
    [
        ["train_test.csv", "4,309 raw rows", "Labeled development data"],
        ["validation.csv", "12,000 rows", "Final unlabeled predictions"],
        ["december_chart_inputs.csv", "31 rows", "Fixed December chart inputs"],
    ],
)

doc.add_paragraph(
    "The development dataset contained 4,308 usable labeled observations "
    "after excluding one record with a missing posted_rate target. The "
    "target variable was posted_rate."
)

# 3. EDA
doc.add_heading("3. Exploratory Data Analysis", level=1)
doc.add_paragraph(
    "The usable target values had a mean of $2,244.65, median of $1,909.33, "
    "standard deviation of $1,437.80, and range from $67.80 to $24,140.21."
)
doc.add_paragraph(
    "Load distance ranged from 70 to 3,342.6, with a mean of 1,138.37. "
    "The equipment categories were Dry Van (2,492 records), Reefer "
    "(1,027 records), and Flatbed (789 records)."
)
doc.add_paragraph(
    "Pearson correlations with posted_rate were approximately 0.898 for "
    "distance, -0.608 for quote_signal, 0.039 for weight, and 0.003 for "
    "market_index. These are descriptive associations, not causal effects."
)
doc.add_paragraph(
    "The data covered January 1–28, 2025. Most dates had between 145 and "
    "189 records; January 28 had only 13 usable labeled records."
)

# 4. Data quality
doc.add_heading("4. Data Quality and Treatment", level=1)
add_bullet(
    "One row with a missing posted_rate target was excluded from supervised "
    "training and evaluation."
)
add_bullet(
    "There were 31 missing weight values among the usable labeled rows. "
    "The 28 negative weight values were treated as invalid and converted "
    "to missing values."
)
add_bullet(
    "Missing numeric values were imputed using the training pipeline's "
    "median imputation."
)
add_bullet(
    "Categorical variables were imputed using the most frequent category "
    "and one-hot encoded. Unseen categories were handled by the encoder."
)
add_bullet(
    "Extreme target values were retained; no target observations were "
    "removed solely for being large."
)

# 5. Features
doc.add_heading("5. Feature Engineering", level=1)
doc.add_paragraph(
    "The final feature set used fields available across the training, "
    "validation, and December datasets: pickup, delivery, distance, "
    "equipment, and weight. Date was transformed into month, day of month, "
    "and day of week. Log-transformed distance was also included."
)
doc.add_paragraph(
    "quote_signal and market_index were not used in the final feature set "
    "because they were not available in the fixed December chart inputs. "
    "Coordinates were also excluded because they were not present in the "
    "December input schema."
)

# 6. Split
doc.add_heading("6. Training and Validation Strategy", level=1)
add_table(
    ["Partition", "Date range", "Usable records"],
    [
        ["Training", "January 1–21, 2025", "3,331"],
        ["Holdout validation", "January 22–28, 2025", "977"],
        ["Total", "January 1–28, 2025", "4,308"],
    ],
)
doc.add_paragraph(
    "A chronological split was used rather than a random split. The model "
    "was trained on earlier observations and evaluated on later observations "
    "to better reflect prediction on future loads. The holdout includes "
    "13 usable records from January 28."
)

# 7. Model comparison
doc.add_heading("7. Model Evaluation", level=1)
doc.add_paragraph(
    "Five regression approaches were evaluated on the same chronological "
    "holdout. MAE was used as the primary selection metric, with RMSE and "
    "R² also reported."
)

model_rows = [
    ["Median Baseline", "$1,075.42", "$1,489.75", "-0.0343"],
    ["Ridge Regression", "$158.78", "$679.11", "0.7851"],
    ["Random Forest", "$142.22", "$686.87", "0.7801"],
    ["Extra Trees", "$135.46", "$680.20", "0.7844"],
    ["HistGradientBoosting", "$163.43", "$692.81", "0.7763"],
]
add_table(
    ["Model", "MAE", "RMSE", "R²"],
    model_rows
)

doc.add_paragraph(
    "Extra Trees achieved the lowest holdout MAE of $135.46 and was selected "
    "as the final model. Its holdout RMSE was $680.20 and R² was 0.7844. "
    "The difference between MAE and RMSE indicates that some prediction "
    "errors were substantially larger than the typical absolute error."
)

# 8. Final model and predictions
doc.add_heading("8. Final Model and Prediction Generation", level=1)
doc.add_paragraph(
    "After model selection, the selected Extra Trees pipeline was retrained "
    "using all 4,308 labeled development records. The resulting model was "
    "used to generate predictions for the 12,000 validation records and "
    "the 31 fixed December inputs."
)
add_table(
    ["Output", "Result"],
    [
        ["Final validation predictions", f"{len(validation_predictions):,} rows"],
        ["December predictions", f"{len(december):,} rows"],
        ["Selected model", "Extra Trees"],
    ],
)
doc.add_paragraph(
    "The final validation file contains load_id and predicted_rate. "
    "The December input file contains the required original fields together "
    "with predicted_rate."
)

# 9. Scorer
doc.add_heading("9. Official Scorer Verification", level=1)
add_bullet("Validated all 12,000 final validation predictions.")
add_bullet("Validated all 31 fixed December predictions.")
add_bullet("Generated scorer_results/candidate_december.png successfully.")
doc.add_paragraph(
    "The supplied scorer completed successfully. It validates the output "
    "files and generates the required chart. It does not calculate the "
    "official final validation performance metrics; Spotter calculates "
    "those after submission. The January chronological holdout metrics "
    "reported above are internal model-selection results, not official "
    "Spotter validation metrics."
)

# 10. Chart
doc.add_heading("10. December 2025 Predicted Rate Chart", level=1)
doc.add_paragraph(
    "The following chart was generated by the supplied assessment scorer "
    "from the 31 fixed December prediction records."
)
doc.add_picture(str(CHART_FILE), width=Inches(6.3))
doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

# 11. Reproducibility
doc.add_heading("11. Reproducibility", level=1)
doc.add_paragraph(
    "Install dependencies and execute the training and scoring steps "
    "from the repository root:"
)
commands = (
    "python3 -m pip install -r requirements.txt\n"
    "python3 src/eda.py\n"
    "python3 src/train.py\n"
    "python3 score.py --predictions validation_predictions.csv "
    "--december-predictions data/december_chart_inputs.csv"
)
p = doc.add_paragraph()
run = p.add_run(commands)
run.font.name = "Courier New"
run.font.size = Pt(8)

doc.add_paragraph(
    "The training script writes the fitted model and evaluation artifacts "
    "under outputs/. The scorer writes the December chart under "
    "scorer_results/."
)

# Footer
for sec in doc.sections:
    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run("Freight Rate Prediction Challenge | Assessment Report")

output_path = REPORT_DIR / "Freight_Rate_Prediction_Assessment_Report.docx"
doc.save(output_path)

print(f"Report created: {output_path}")
print(f"Model comparison source: {COMPARISON_FILE}")
print(f"Metadata source: {METADATA_FILE}")
print(f"Embedded chart: {CHART_FILE}")
