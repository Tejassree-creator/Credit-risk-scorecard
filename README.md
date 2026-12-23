# Credit-risk-scorecard-cum-lending-decision
Credit Risk Scorecard: From Raw Data to a Deployable Lending Decision Tool

An end-to-end, regulator-style credit scorecard built on the Give Me Some Credit dataset. It covers feature binning with WoE/IV, a logistic regression scorecard scaled to points, out-of-time validation, a risk-based approve/price/decline policy, model-monitoring design, and an interactive calculator.

# Live Streamlit Credit Score cum Lending Decision Calculator App | Author: Tejassree M

<img width="407" height="407" alt="image" src="https://github.com/user-attachments/assets/f60fa8f7-3fd1-4a4c-85a7-7f3136997521" />


## 1. Business Problem

Digital lenders and banks must decide, in seconds and at scale, who to lend to and at what price. Two costs pull in opposite directions:

Approving too many risky borrowers raises credit losses and provisioning.
Declining too many good borrowers gives up revenue and slows growth.

A scorecard turns a borrower's profile into a single, explainable number. Lenders then use that number to set cutoffs, pricing tiers and limits, and to monitor risk over time.

Objective: predict the probability that a borrower becomes seriously delinquent (90+ days past due) within two years, and convert that into a transparent credit score and a decision policy.

Why a scorecard, not a black box? Logistic regression on WoE-transformed bins is monotonic, easy to explain to credit committees and auditors, and gives every applicant reason codes (which features added or removed points). Those properties matter in regulated lending.

## 2. Dataset & OOT Split

Source: Give Me Some Credit (Kaggle), cs-training.csv. The data is not redistributed in this repository; download it from Kaggle.

<img width="691" height="445" alt="image" src="https://github.com/user-attachments/assets/eef24d97-4e28-4ba3-a041-cf0a063bfc1b" />


Split design

The dataset has no date column, so a true out-of-time split is not possible. To demonstrate the monitoring workflow, I built a simulated OOT set:

<img width="658" height="222" alt="image" src="https://github.com/user-attachments/assets/799a69d2-959d-4bea-bac1-bea78fd3b055" />


Splits are stratified on the target, so default rates match across sets.
The OOT set has artificial drift in DebtRatio (about +15%) and MonthlyIncome (about +10%), with random noise. This is a demonstration of PSI/CSI monitoring, not evidence of real temporal stability.
All binning, imputation logic and model fitting use Train only, so there is no leakage into Test or OOT.

## 3. WoE / IV Feature Selection

Every feature is binned with optbinning (BinningProcess) using monotonic_trend="auto_asc_desc", so each variable's risk trend is either rising or falling with no zig-zag.

Weight of Evidence (WoE) measures how strongly a bin separates good from bad borrowers.
Information Value (IV) summarises each feature's overall predictive power.
Missing values get their own bin, with their own WoE and points, instead of being imputed.
Selection rule: features with IV < 0.02 are dropped as non-predictive.

<img width="688" height="342" alt="image" src="https://github.com/user-attachments/assets/c5208214-b65a-489c-91b2-0843bc62c00e" />


<img width="650" height="271" alt="image" src="https://github.com/user-attachments/assets/6490e5f3-4ea0-4a4b-9991-2ef78789ec36" />

## 4. Scorecard Development

The binned, WoE-transformed features feed a logistic regression wrapped in optbinning.Scorecard.

Score scaling (pdo_odds):

<img width="676" height="212" alt="image" src="https://github.com/user-attachments/assets/0cdaa370-8823-443a-9378-d31aeec5ad68" />

Higher score means lower risk. The final output is a points table listing every feature, its bin ranges, WoE and the exact points assigned, so a score can be reproduced by hand.

<img width="837" height="632" alt="image" src="https://github.com/user-attachments/assets/d4787c9a-1ee6-4750-8a44-c8a62162a325" />
<img width="712" height="83" alt="image" src="https://github.com/user-attachments/assets/a28821d5-6de1-4b05-afb3-89b41efc435b" />
<img width="312" height="45" alt="image" src="https://github.com/user-attachments/assets/f007768c-dd5a-494a-8852-1d34ad211f00" />

## 5. Validation Results

<img width="556" height="447" alt="image" src="https://github.com/user-attachments/assets/045e3382-1bc4-425a-b83e-91eaebf85f59" />

Gini = 2 × AUC − 1
KS = maximum separation between the cumulative good and bad score distributions

ROC and calibration curves

<img width="1242" height="493" alt="image" src="https://github.com/user-attachments/assets/fd3eeb10-961e-4ed0-9726-c1ae2e87935a" />

Reading the Results

- Train vs Test: The Train AUC (0.8528) and Test AUC (0.8570) are very close, with a difference of only 0.0042 (0.42 percentage points), suggesting minimal overfitting and good generalisation of the scorecard to unseen data.

- Calibration: The calibration curves for Train, Test and OOT remain close to the perfect calibration diagonal across the deciles, indicating that the predicted probabilities of default are generally consistent with the observed default rates. Minor deviations are visible, particularly in the higher predicted default probability range.

- OOT: The OOT AUC (0.8503) is only marginally lower than the Train AUC (0.8528), indicating no significant deterioration in the model's discriminatory ability under the simulated population drift. The OOT mean predicted default probability (6.47%) is also slightly below its observed default rate (6.68%), suggesting minor underestimation of default risk.

Overall conclusion
The scorecard demonstrates stable discriminatory power, minimal overfitting and reasonably good calibration across Train, Test and OOT datasets. Its performance remains largely consistent even under the simulated population drift.

## 6. Approve / Price / Decline Policy

Applicants are grouped into five risk bands. Cutoffs start at fixed values (660 / 620 / 580 / 540) and switch to Train-score quantiles if any band would hold under 5% of applicants. Bad rates are measured on the Test set.

<img width="970" height="142" alt="image" src="https://github.com/user-attachments/assets/e124eb1a-88c2-4fb2-9793-e9d49f357d07" />

<img width="978" height="545" alt="image" src="https://github.com/user-attachments/assets/3cb19b52-74a4-4e24-9639-872c23622f60" />

## 7. PSI / CSI Governance Monitoring Plan

A deployed model needs ongoing checks that its inputs and outputs still look like the data it was built on.

Metrics
PSI (Population Stability Index): compares the score distribution in 10 Train-decile bins against recent applicants.
CSI (Characteristic Stability Index): the same calculation for each input feature, using the scorecard's own bins. A rise in the Missing bin counts as drift, which often points to a data-pipeline issue.

<img width="686" height="302" alt="image" src="https://github.com/user-attachments/assets/1da5c466-2eb5-4ddc-8d45-e99fe257287b" />

<img width="677" height="487" alt="image" src="https://github.com/user-attachments/assets/0a64798b-88c8-436a-8638-d79f613ff4e2" />

<img width="1070" height="483" alt="image" src="https://github.com/user-attachments/assets/9dc50626-a1b8-473b-9b13-86c191d55456" />

<img width="682" height="646" alt="image" src="https://github.com/user-attachments/assets/9be7bdbf-a318-47a4-9ead-f35ccfc7c3df" />

Retraining triggers: score PSI Red, two consecutive Amber months, Gini falling more than 5 points (0.05) from the development value, or a material change in product, channel or data source.

<img width="882" height="333" alt="image" src="https://github.com/user-attachments/assets/21eb0f8a-70ac-4269-a385-020ea19b0750" />

<img width="906" height="166" alt="image" src="https://github.com/user-attachments/assets/897c0f56-4b3f-40ea-8011-5152fc99dd0b" />

## 8. Live Streamlit Calculator

Option 1: Run it again each time

Open a terminal in the folder with app.py, scorecard_model.pkl and scorecard_meta.json.
Run streamlit run app.py.
Streamlit will open the browser itself.

Option 2: Open the calculator using the link : https://credit-risk-scorecard-app.streamlit.app/

Enter an applicant's details with sliders and the app returns:

Credit score and probability of default
Risk band (A to E) and Approve / Price / Decline decision
A points breakdown showing which features added or removed the most points compared with the average training applicant, giving the applicant reason codes


<img width="1917" height="867" alt="image" src="https://github.com/user-attachments/assets/187606a0-c432-4fa6-88dc-17fc17523711" />

## 9. Repository Structure & How to Run

├── app.py                       # Streamlit calculator
├── scorecard_model.pkl          # Fitted scorecard
├── scorecard_meta.json          # Slider ranges, band cutoffs, reference points
├── requirements.txt

download cs-training.csv from Kaggle, place it in the project folder, and run the scripts in the order above (each builds on the previous one in the same session, such as a Colab notebook)

Run the app locally:

pip install -r requirements.txt
streamlit run app.py

Tech stack: Python, pandas, NumPy, scikit-learn, optbinning, matplotlib, Streamlit.

## 10. Limitations & Next Steps

* **Simulated Out-of-Time (OOT) Drift:** Because this public dataset has no date column, I artificially added drift to the OOT split to test the PSI monitoring pipeline rather than measuring real calendar drift.
* **Illustrative Pricing & Loss Data:** The dataset does not include actual lender funding costs or Loss Given Default (LGD), so the interest rate tiers in the policy table are realistic examples rather than profit-optimized rates.
* **Missing Rejected Applicants (Reject Inference):** The dataset only includes borrowers who were approved for credit. In production, a bank would apply *reject inference* to account for applicants who were declined.
* **Fair Lending & Compliance Review:** Demographic features such as `age` require formal legal and compliance approval before being used in live lending decisions.
* **Future Improvements:**
  * Build a **challenger model** (e.g., monotonic gradient boosting) to benchmark against the logistic scorecard.
  * Optimize approval cutoffs using **expected profit and loss (ECL)** rather than bad-rate thresholds alone.
  * Automate monthly **PSI, CSI, and Gini tracking** on matured loan cohorts in a live dashboard.




