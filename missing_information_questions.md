# Targeted Author Confirmation Questions

**Document:** `missing_information_questions.md`  
**Purpose:** Collect strictly non-deducible administrative, institutional, and release information for final paper formatting. All experimental, algorithmic, and numerical details have already been verified directly from the codebase.

---

### Question 1: Author Details and Institutional Affiliation
- What are the final confirmed author names, author order, academic affiliations, and institutional email addresses for the paper title block?
- *Current placeholder:* `Anonymous Authors, Department of Computer Science and Biomedical Engineering`.

### Question 2: Research Funding & Grant Formal Recognition
- Are there specific research grants, fellowship awards, or funding agencies that must be formally acknowledged in `acknowledgement.tex`?
- *Example format:* "This work was supported in part by [Funding Agency Name] under Grant [Grant Number: XXXXXXXX]."
- *If no external grant funded the project, we will state:* "The authors acknowledge the computing resources and facilities provided by the Department of Computer Science and Biomedical Engineering."

### Question 3: Code and Model Checkpoint Release Strategy
- How should the public repository be referenced in `data_availability.tex`?
  - **Option A (Pre-Publication GitHub):** Provide a real GitHub URL (e.g., `https://github.com/<username>/SCALE-Former`).
  - **Option B (Anonymous / Double-Blind Review):** Provide an anonymous review link (e.g., `https://anonymous.4open.science/r/SCALE-Former`).
  - **Option C (Standard IEEE Statement):** State that "Code and trained checkpoints will be made publicly available upon publication (or upon request from the corresponding author)."

### Question 4: Target IEEE Publication Venue & Page Constraints
- Which specific IEEE venue are you targeting for this submission?
  - Examples:
    - **IEEE ISBI (International Symposium on Biomedical Imaging):** 4-page strict limit + 1 page references.
    - **IEEE EMBC (Engineering in Medicine and Biology Conference):** 4-page limit.
    - **IEEE BHI (Biomedical and Health Informatics):** 4-page limit.
    - **IEEE Transactions / Journal (e.g., TMI, JBHI):** 8--12 pages.
- Knowing the venue will confirm whether optional figures (Figures 3, 4, 5) should be embedded into the main text or reserved for a supplementary document.

### Question 5: GPU & Cloud Computing Infrastructure Credits
- Did your computational experiments (NVIDIA Tesla T4 training and evaluation runs) utilize university departmental servers, Kaggle GPU quotas, or external cloud credits (e.g., Google Cloud Research Credits, AWS Cloud)?
- If specific cloud credits were awarded, would you like the cloud provider acknowledged in the final acknowledgment section?
