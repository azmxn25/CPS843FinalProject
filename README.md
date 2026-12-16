# CPS843 — Robust Handwritten Digit Recognition

This package contains a working research prototype and editable LaTeX drafts. It compares pixel SVM, HOG SVM, CNN and an augmented CNN on scikit-learn's bundled Optical Recognition of Handwritten Digits subset. The numerical results and figures were produced by running `experiment.py`, not transcribed from a paper.

## Reproduce the experiment

Use Python 3.11 or 3.12 and a CPU. From this directory:

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python experiment.py
```

For CPU-only PyTorch, see https://pytorch.org/get-started/locally/ for the appropriate installation command if needed. The digits dataset is bundled with scikit-learn; no dataset download is required. The first run saves metrics, fixed indices, predictions, CNN weights and vector figures to `outputs/`. Library versions are recorded in `outputs/results.json`. Exact reproducibility may vary by platform and software version.

- `metrics.csv`: 28 model/condition results (accuracy and macro-F1 are fractions).
- `results.json`: split sizes, versions, SVM tuning grid, CNN training histories, and metrics.
- `splits.npz` and `predictions.npz`: indices and true/predicted test labels.
- `CNN.pt`, `Augmented_CNN.pt`: trained PyTorch model state dictionaries.
- `*.pdf` in `outputs/`: generated figures referenced by the report.

## Edit the reports

`progress_report.tex` is a one-page single-column report; `final_report.tex` uses the official IEEEtran conference class. Open in Overleaf or install a TeX distribution including IEEEtran and TikZ, then compile each source with pdfLaTeX (compile final report twice to resolve citations and cross-references). Keep the `outputs/` directory beside the `.tex` files.

Before submitting, replace the author, D2L group, contribution and code-URL placeholders with the actual information. Confirm the affiliation and topic with your group if applicable. Upload the code and requirements to your own GitHub repository or Google Drive, verify the sharing permissions, and insert the actual link at the end of the final abstract. No repository was created or shared automatically. Review and reproduce the work yourself, revise the drafts in your own words, and comply with your instructor's academic integrity and AI-use policies. The timeline is a suggested plan, not a claim of work already done by any student.

## External resources

The dataset and methodological literature are cited in the reports. The Python implementation uses public scikit-learn, scikit-image, SciPy, PyTorch, NumPy and Matplotlib APIs. No external model weights or copied third-party project code are used.
