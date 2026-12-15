# Image Validation Instructions for Annotators

1. **Open your assigned CSV file** (`human_eval_sheet_annotator_X.csv`) in a spreadsheet program (such as Excel, Google Sheets, LibreOffice Calc, or a plain text editor).
   - You will see three columns: `sample_id`, `true_class`, and `human_valid` (initially blank).
2. **For each row (`sample_001` through `sample_220`), open the matching image** inside the `images/` folder (for example, `images/sample_001.png`).
   - **Top banner:** Shows the `sample_id` and the object label (`class`).
   - **Left side:** The clean **Original** image.
   - **Right side:** The **Transformed** (modified) image.
3. **Judge whether the transformed image preserves the object** compared to the original image on the left, and enter **`1`** or **`0`** in the `human_valid` column:
   - Enter **`1` (Valid)** if the transformed image on the right still clearly represents the labeled object (`true_class`) when compared to the original image on the left.
   - Enter **`0` (Invalid)** if the image on the right is too distorted, noisy, blurry, dark/bright, shifted, or obscured to reliably preserve the labeled object.
4. **Follow these formatting rules as you work:**
   - Enter **only `0` or `1`** in the `human_valid` column (no text such as `"yes"`, `"no"`, or `"maybe"`).
   - Do **not** leave any rows blank.
   - Do **not** delete, add, rename, or reorder any rows or columns.
   - Save your progress periodically.

---

## Before commiting, check the following

Before returning your sheet, run through this quick checklist:

1. **Check for completeness:** Confirm every row from `sample_001` to `sample_220` has a value in the `human_valid` column (220 ratings total, zero blank cells).
2. **Check the values:** Confirm the `human_valid` column contains only `0` and `1`, and that `sample_id` and `true_class` were not modified or re-sorted.
3. **Save in CSV format:** Save the file as a **`.csv`** file (not `.xlsx` or `.numbers`) and keep the exact original filename assigned to you (for example, `human_eval_sheet_annotator_1.csv`).
4. **Return the file:** Send only your completed `human_eval_sheet_annotator_X.csv` file back to the study coordinator (you do not need to send back the `images/` folder).
