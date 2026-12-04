# Analyzing Estonians' reading habits

## What is this for?
This project is for training classification models that predict (goal 1a) if a person is a reader or not, and (goal 1b) if they are a reader, then how many books they've read in the last six months.
Furthermore, the project is for analyzing which of the questionnaire's questions play the greatest role (goal 2 aka Principal Component Analysis) in determining the aforementioned predictions.
The results could prove useful in an educational context for predicting which students might not be readers, understanding why they don't read, and how to help them.

## Structure
- The main goals and their results are in `main.ipynb`.
- `Answer.py` holds the typing information and shapes for the dataset's dataframe.
  - `polars` dataframe typing uses `typol`
- `is_reader_util.py` contains the code responsible for training, predicting, and visualizing the classification model for goal 1a.
- `habits_util.py` similar code for goal 1b.

## How to run
I recommend using `uv sync` to first install the dependencies, then use your preferred Jupyter notebook environment to run the code cells in `main.ipynb`.

Due to a recent major update to `polars`, `typol` does not work without a tiny patch, which is included in the file named `fix-typol.patch`.
To apply this patch, use `patch -p0 < fix-typol.patch`. The patch modifies `frame.py` under `.venv/lib/python3.14/site-packages/typol/` to remove a deprecated import and method.

NB! The patch is intended for Python 3.14 and will fail for other versions, though it can easily be updated.

## Dataset information
### Dataset name
Eestlane loeb: raamatuaasta lugemisuuring 2025

### Dataset description
General trends and changes in Estonians' book consumption and reading interests, to examine the diversity of reading interests and preferences, and to explain the social and cultural factors that promote or diminish interest in books.

### Dataset methodology
Web-based questionnaire, focus group interviews

### Files in the dataset
- Lugeja25.tab
  - Tab-separated results from the study, each line is a person's answers.
- Datamap_Lugeja25.xlsm
  - Explanations about the variables and how to read the results

### Dataset authors
- Marge Allandi - Eesti Rahvusraamatukogu
- Jaanika Anderson - Tartu Ülikooli raamatukogu
- Kaisa Esko - Kantar Emor
- Maarja Hollo - Eesti Kirjandusmuuseum
- Ragne Kõuts-Klemm - Tartu Ülikooli ühiskonnateaduste instituut
- Margus Küppar - Eesti Rahvusraamatukogu
- Marin Laak - Eesti Kirjandusmuuseum
- Marju Lauristin - Tartu Ülikooli ühiskonnateaduste instituut
- Liina Luhats-Ulman - Eesti Rahvusraamatukogu
- Virgo Siil - Tartu Ülikooli ühiskonnateaduste instituut
- Riina Tamm - Eesti Rahvusraamatukogu
- Kristel Veimann - Eesti Rahvusraamatukogu
- Peeter Vihalemm - Tartu Ülikooli ühiskonnateaduste instituut
- Aivar Voog - Kantar Emor

