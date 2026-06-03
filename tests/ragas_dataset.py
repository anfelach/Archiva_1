"""
RAGAS Ground Truth Dataset — 48 questions across Diabetes, Hypertension, Cholesterol.
Ground truths are derived directly from the top retrieved chunks in the FAISS guidelines indexes.
"""

RAGAS_QUESTIONS = [

    # ── DIABETES (Q1–Q16) ──────────────────────────────────────────────────────

    {
        "id": "DIA_Q01",
        "domain": "diabetes",
        "question": "What HbA1c level confirms a diabetes diagnosis per ADA 2025 guidelines?",
        "ground_truth": (
            "According to ADA guidelines, an HbA1c of 6.5% or higher (≥48 mmol/mol) confirms a "
            "diabetes diagnosis. The test must be performed in a laboratory using a method certified "
            "by the National Glycohemoglobin Standardization Program (NGSP) and standardized to the "
            "DCCT assay. In the absence of unequivocal hyperglycemia, the result must be confirmed "
            "by a repeat test."
        ),
    },
    {
        "id": "DIA_Q02",
        "domain": "diabetes",
        "question": "What fasting plasma glucose level confirms diabetes on two separate occasions?",
        "ground_truth": (
            "A fasting plasma glucose (FPG) of 126 mg/dL (7.0 mmol/L) or higher on two separate "
            "occasions confirms diabetes. Fasting is defined as no caloric intake for at least 8 hours. "
            "If a single test result is in the diabetic range but symptoms are absent, a second "
            "confirmatory test on a different day is required."
        ),
    },
    {
        "id": "DIA_Q03",
        "domain": "diabetes",
        "question": "What 2-hour OGTT value confirms diabetes mellitus?",
        "ground_truth": (
            "A 2-hour plasma glucose value of 200 mg/dL (11.1 mmol/L) or higher during an oral "
            "glucose tolerance test (OGTT) confirms diabetes mellitus. The OGTT is performed after "
            "an overnight fast of at least 8 hours using a 75g glucose load. For gestational diabetes "
            "screening, the diagnostic thresholds differ: fasting ≥92, 1-hour ≥180, and 2-hour "
            "≥153 mg/dL."
        ),
    },
    {
        "id": "DIA_Q04",
        "domain": "diabetes",
        "question": "What is the recommended first-line pharmacological therapy for type 2 diabetes per ADA?",
        "ground_truth": (
            "Metformin is recommended as the preferred first-line pharmacological agent for type 2 "
            "diabetes when lifestyle modifications alone are insufficient to achieve glycemic goals, "
            "provided the patient has no specific contraindications. For patients with established "
            "cardiovascular disease, heart failure, or chronic kidney disease, ADA recommends "
            "considering GLP-1 receptor agonists or SGLT-2 inhibitors as first-line or early "
            "add-on therapies regardless of HbA1c level."
        ),
    },
    {
        "id": "DIA_Q05",
        "domain": "diabetes",
        "question": "What lifestyle interventions does ADA recommend for patients with prediabetes?",
        "ground_truth": (
            "ADA recommends lifestyle intervention for patients with prediabetes, including weight "
            "loss of 5–7% of body weight for those who are overweight or obese, increased physical "
            "activity (at least 150 minutes per week of moderate-intensity aerobic activity), and "
            "medical nutrition therapy. These interventions reduce ASCVD risk factors such as "
            "hypertension and dyslipidemia and can delay or prevent progression to type 2 diabetes."
        ),
    },
    {
        "id": "DIA_Q06",
        "domain": "diabetes",
        "question": "What HbA1c target is recommended for most non-pregnant adults with type 2 diabetes?",
        "ground_truth": (
            "ADA recommends an HbA1c goal of less than 7% (<53 mmol/mol) for most non-pregnant "
            "adults with type 2 diabetes. This target is appropriate when it can be achieved safely "
            "without significant hypoglycemia. More stringent targets (e.g., <6.5%) may be appropriate "
            "for selected patients, while less stringent targets (e.g., <8%) are acceptable for those "
            "with a history of severe hypoglycemia, limited life expectancy, or advanced complications."
        ),
    },
    {
        "id": "DIA_Q07",
        "domain": "diabetes",
        "question": "How frequently should HbA1c be tested in patients with well-controlled type 2 diabetes?",
        "ground_truth": (
            "Adults with type 1 or type 2 diabetes who have achieved and are maintaining glucose "
            "levels within their goal range may only need HbA1c testing twice a year. For individuals "
            "with less stable glucose levels, those on intensive care plans, or those not meeting "
            "treatment goals, more frequent testing (approximately every 3 months) is recommended. "
            "ADA recommends assessing glycemic status at least two times a year in stable patients."
        ),
    },
    {
        "id": "DIA_Q08",
        "domain": "diabetes",
        "question": "What self-monitoring of blood glucose frequency is recommended for insulin-treated diabetes?",
        "ground_truth": (
            "ADA recommends assessing glycemic status by HbA1c and/or continuous glucose monitoring "
            "(CGM) metrics such as time in range, time above range, and time below range. For "
            "insulin-treated patients, more frequent blood glucose monitoring is recommended — at "
            "least every 3 months for those not meeting glycemic targets. CGM is preferred over "
            "self-monitoring of blood glucose (SMBG) alone for most insulin-treated patients as it "
            "provides richer data on glucose patterns."
        ),
    },
    {
        "id": "DIA_Q09",
        "domain": "diabetes",
        "question": "What cardiovascular risk factors are associated with type 2 diabetes per ADA guidelines?",
        "ground_truth": (
            "ADA guidelines identify several cardiovascular risk factors strongly associated with "
            "type 2 diabetes, including hypertension, dyslipidemia (elevated LDL-C, low HDL-C, "
            "high triglycerides), obesity, physical inactivity, and smoking. Comprehensive management "
            "of these risk factors is recommended for adults with type 2 diabetes to reduce ASCVD "
            "morbidity and mortality. Blood pressure control, lipid management, and antiplatelet "
            "therapy are key components of cardiovascular risk reduction in diabetes."
        ),
    },
    {
        "id": "DIA_Q10",
        "domain": "diabetes",
        "question": "What HbA1c level is associated with increased risk of diabetes complications?",
        "ground_truth": (
            "An HbA1c of 5.7% (39 mmol/mol) or higher is associated with significantly increased "
            "diabetes risk similar to high-risk participants in the Diabetes Prevention Program. "
            "Risk of complications increases progressively above 7%. Sustained HbA1c above 8–9% "
            "is associated with elevated risk of microvascular complications (retinopathy, nephropathy, "
            "neuropathy) and is a strong predictor of subsequent cardiovascular events. Baseline "
            "HbA1c is a stronger predictor of future diabetes and CV events than fasting glucose."
        ),
    },
    {
        "id": "DIA_Q11",
        "domain": "diabetes",
        "question": "My HbA1c came back as 7.2%. What does this mean?",
        "ground_truth": (
            "An HbA1c of 7.2% is above the ADA recommended target of <7% for most non-pregnant "
            "adults with type 2 diabetes, indicating that blood glucose is not optimally controlled. "
            "It confirms a diagnosis of diabetes (≥6.5%) and suggests that current management — "
            "whether lifestyle changes or medications — may need to be adjusted. The ADA recommends "
            "reassessing glycemic management every 3 months in patients not at goal."
        ),
    },
    {
        "id": "DIA_Q12",
        "domain": "diabetes",
        "question": "My doctor said my HbA1c is 6.1%. Should I be worried?",
        "ground_truth": (
            "An HbA1c of 6.1% falls in the prediabetes range (5.7–6.4% per ADA). It is below the "
            "diagnostic threshold for diabetes (≥6.5%) but indicates impaired glucose regulation "
            "and an elevated risk of progressing to type 2 diabetes. ADA recommends lifestyle "
            "interventions including weight loss, increased physical activity, and dietary changes "
            "to prevent or delay diabetes progression in individuals with prediabetes."
        ),
    },
    {
        "id": "DIA_Q13",
        "domain": "diabetes",
        "question": "My HbA1c is 5.3%. Is this healthy?",
        "ground_truth": (
            "An HbA1c of 5.3% is within the normal range (below 5.7%) and is not indicative of "
            "prediabetes or diabetes. According to ADA guidelines, an HbA1c below 5.7% is considered "
            "normal. However, individuals with risk factors for diabetes should still have periodic "
            "screening. Maintaining a healthy lifestyle with regular physical activity and a balanced "
            "diet is recommended to keep glucose levels in this healthy range."
        ),
    },
    {
        "id": "DIA_Q14",
        "domain": "diabetes",
        "question": "My fasting blood glucose was 132 mg/dL on two separate tests. What does this mean?",
        "ground_truth": (
            "A fasting blood glucose of 132 mg/dL on two separate occasions confirms a diagnosis of "
            "diabetes mellitus. The ADA diagnostic threshold is a fasting glucose of 126 mg/dL "
            "(7.0 mmol/L) or higher. Normal fasting glucose is below 100 mg/dL, and prediabetes is "
            "defined as 100–125 mg/dL. At 132 mg/dL, clinical evaluation, initiation of lifestyle "
            "modification, and likely pharmacological therapy should be discussed with a physician."
        ),
    },
    {
        "id": "DIA_Q15",
        "domain": "diabetes",
        "question": "I was just told I have type 2 diabetes. What lifestyle changes does ADA recommend?",
        "ground_truth": (
            "ADA recommends comprehensive lifestyle changes for newly diagnosed type 2 diabetes, "
            "including medical nutrition therapy (a healthy eating pattern emphasizing vegetables, "
            "whole grains, lean proteins, and low saturated fat), at least 150 minutes per week of "
            "moderate-intensity aerobic physical activity, and weight loss of 5–7% of body weight "
            "for overweight or obese individuals. Reduction of sedentary time and smoking cessation "
            "are also recommended. These changes can significantly improve glycemic control and "
            "reduce cardiovascular risk."
        ),
    },
    {
        "id": "DIA_Q16",
        "domain": "diabetes",
        "question": "My HbA1c is 9.5%. My doctor is very concerned. What do guidelines say about this level?",
        "ground_truth": (
            "An HbA1c of 9.5% indicates poorly controlled diabetes and is associated with a "
            "substantially elevated risk of microvascular complications including retinopathy, "
            "nephropathy, and neuropathy, as well as cardiovascular events. The ADA considers an "
            "HbA1c above 9% to represent very poor glycemic control requiring immediate intensification "
            "of therapy. Treatment may include initiation or intensification of pharmacological agents "
            "such as insulin or GLP-1 receptor agonists, alongside lifestyle modifications."
        ),
    },

    # ── HYPERTENSION (Q17–Q32) ─────────────────────────────────────────────────

    {
        "id": "HTN_Q17",
        "domain": "hypertension",
        "question": "What blood pressure reading defines Stage 1 hypertension per AHA 2017 guidelines?",
        "ground_truth": (
            "Per the 2017 AHA/ACC guidelines, Stage 1 hypertension is defined as a systolic blood "
            "pressure of 130–139 mmHg or a diastolic blood pressure of 80–89 mmHg. This is a lower "
            "threshold than previous definitions and reflects evidence that cardiovascular risk begins "
            "to increase significantly above 130/80 mmHg. Management at this stage includes lifestyle "
            "modifications and, for high-risk individuals, consideration of antihypertensive medication."
        ),
    },
    {
        "id": "HTN_Q18",
        "domain": "hypertension",
        "question": "What blood pressure reading defines Stage 2 hypertension per AHA 2017 guidelines?",
        "ground_truth": (
            "Per the 2017 AHA/ACC guidelines, Stage 2 hypertension is defined as a systolic blood "
            "pressure of 140 mmHg or higher, or a diastolic blood pressure of 90 mmHg or higher. "
            "Patients with Stage 2 hypertension should be evaluated by a clinician within 1 month "
            "and typically require a combination of lifestyle modification and antihypertensive drug "
            "therapy, usually with two agents of different classes."
        ),
    },
    {
        "id": "HTN_Q19",
        "domain": "hypertension",
        "question": "What blood pressure level defines a hypertensive crisis requiring immediate attention?",
        "ground_truth": (
            "A hypertensive emergency is defined as severe hypertension (Grade 3, typically systolic "
            "≥180 mmHg or diastolic ≥120 mmHg) associated with acute symptomatic hypertension-mediated "
            "organ damage (HMOD). This is a life-threatening condition requiring immediate intervention, "
            "usually with intravenous antihypertensive therapy. A hypertensive urgency involves the "
            "same BP levels but without acute organ damage and is managed differently, typically with "
            "oral medications."
        ),
    },
    {
        "id": "HTN_Q20",
        "domain": "hypertension",
        "question": "What medication classes are recommended as first-line treatment for Stage 2 hypertension?",
        "ground_truth": (
            "WHO recommends three medication classes as first-line treatment for hypertension: "
            "(1) thiazide and thiazide-like diuretics, (2) angiotensin-converting enzyme (ACE) "
            "inhibitors or angiotensin receptor blockers (ARBs), and (3) calcium channel blockers "
            "(CCBs). For Stage 2 hypertension, combination therapy with two agents from different "
            "classes is typically recommended from the outset. The choice of agent may be guided by "
            "comorbidities such as diabetes, heart failure, or chronic kidney disease."
        ),
    },
    {
        "id": "HTN_Q21",
        "domain": "hypertension",
        "question": "What lifestyle modifications are recommended for elevated blood pressure per AHA guidelines?",
        "ground_truth": (
            "ESH and AHA recommend the following lifestyle modifications for elevated blood pressure: "
            "weight reduction in overweight or obese individuals, adherence to a heart-healthy diet "
            "(preferably DASH diet including vegetables, fruits, low-fat dairy, reduced saturated fat), "
            "reduced sodium intake, increased physical activity (aerobic exercise), moderation of "
            "alcohol consumption, and smoking cessation. These measures can meaningfully lower systolic "
            "BP and reduce cardiovascular risk."
        ),
    },
    {
        "id": "HTN_Q22",
        "domain": "hypertension",
        "question": "What blood pressure target is recommended for patients with hypertension and diabetes?",
        "ground_truth": (
            "For patients with hypertension and diabetes, ESH 2023 recommends initiating "
            "pharmacological treatment when systolic BP is ≥140 mmHg or diastolic BP is ≥90 mmHg, "
            "with a treatment goal of less than 130/80 mmHg if well tolerated. This stricter target "
            "is recommended because of the incremental cardiovascular protection it provides, "
            "particularly against stroke, in patients with diabetes. The treatment plan should "
            "also address blood glucose, weight, and dyslipidemia."
        ),
    },
    {
        "id": "HTN_Q23",
        "domain": "hypertension",
        "question": "How often should blood pressure be monitored in patients with Stage 1 hypertension?",
        "ground_truth": (
            "For adults with Stage 1 hypertension initially managed with lifestyle modifications, "
            "AHA recommends a repeat blood pressure evaluation within 3–6 months. For those started "
            "on antihypertensive medication, re-evaluation in 1 month is recommended. For Stage 2 "
            "hypertension, evaluation by a clinician within 1 month and repeat BP assessment after "
            "initiating combination therapy is advised. Once BP is controlled, monitoring every "
            "3–6 months is appropriate."
        ),
    },
    {
        "id": "HTN_Q24",
        "domain": "hypertension",
        "question": "What is the recommended method for confirming a hypertension diagnosis per ESH 2023?",
        "ground_truth": (
            "ESH 2023 and NICE recommend ambulatory blood pressure monitoring (ABPM) as the preferred "
            "method for confirming a hypertension diagnosis. For ABPM, blood pressure should be "
            "recorded at least twice daily (morning and evening) for a minimum of 4 days, ideally 7. "
            "Measurements from the first day are discarded and the average of remaining readings is "
            "used. Home blood pressure monitoring (HBPM) is an acceptable alternative when ABPM is "
            "unsuitable or intolerable."
        ),
    },
    {
        "id": "HTN_Q25",
        "domain": "hypertension",
        "question": "What cardiovascular risk factors are used to stratify hypertension severity per ESH 2023?",
        "ground_truth": (
            "ESH 2023 stratifies hypertension into three stages based on cardiovascular risk: "
            "Stage 1 is uncomplicated hypertension without hypertension-mediated organ damage (HMOD), "
            "diabetes, or cardiovascular disease (CVD). Stage 2 is presence of HMOD, diabetes, or "
            "CKD Stage 3. Stage 3 is presence of established CVD or CKD Stage 4 or 5. This staging "
            "guides treatment intensity. Risk factors evaluated include diabetes, dyslipidemia, "
            "obesity, smoking, family history, and presence of chronic kidney disease."
        ),
    },
    {
        "id": "HTN_Q26",
        "domain": "hypertension",
        "question": "What blood pressure level is associated with significantly increased stroke risk?",
        "ground_truth": (
            "ESH guidelines indicate that a home systolic BP of 145 mmHg or higher is associated "
            "with significantly increased stroke risk and other hypertension-mediated outcomes. "
            "In patients with atrial fibrillation, even a diagnosis of hypertension without severe "
            "elevation is associated with markedly increased risk of stroke and systemic embolism. "
            "Risk increases progressively across different blood pressure levels and extends to very "
            "elderly patients and multiple ethnic groups."
        ),
    },
    {
        "id": "HTN_Q27",
        "domain": "hypertension",
        "question": "My blood pressure reading was 145 over 92 mmHg. What does this mean?",
        "ground_truth": (
            "A blood pressure of 145/92 mmHg is in the Grade 1 hypertension range per ESH 2023 "
            "(systolic 140–159 mmHg or diastolic 90–99 mmHg). Per NICE, a clinic reading ≥140/90 "
            "mmHg should be confirmed with ambulatory blood pressure monitoring (ABPM). This level "
            "indicates elevated blood pressure that requires clinical assessment and likely lifestyle "
            "modification. Pharmacological treatment may also be recommended depending on the overall "
            "cardiovascular risk profile."
        ),
    },
    {
        "id": "HTN_Q28",
        "domain": "hypertension",
        "question": "My systolic pressure has been consistently 126 mmHg. Is this normal?",
        "ground_truth": (
            "A consistent systolic blood pressure of 126 mmHg falls in the 'normal' range per "
            "ESH 2023 (120–129 mmHg systolic), above optimal (<120 mmHg) but below the high-normal "
            "threshold (130–139 mmHg). It does not meet the diagnostic threshold for hypertension "
            "(<140 mmHg per NICE/ESH). No pharmacological treatment is indicated at this level, "
            "but maintaining a heart-healthy lifestyle is advisable to prevent progression."
        ),
    },
    {
        "id": "HTN_Q29",
        "domain": "hypertension",
        "question": "My BP is 134 over 84. My doctor mentioned Stage 1 hypertension. What should I know?",
        "ground_truth": (
            "A blood pressure of 134/84 mmHg falls in the 'high-normal' range per ESH 2023 "
            "(systolic 130–139 mmHg or diastolic 85–89 mmHg) and corresponds to Stage 1 hypertension "
            "per AHA 2017 guidelines (≥130/80 mmHg). At this level, lifestyle modifications are the "
            "primary recommendation: weight reduction, dietary changes (DASH diet), sodium restriction, "
            "increased physical activity, and reduced alcohol consumption. Pharmacological treatment "
            "may be considered for high-risk individuals such as those with diabetes or CVD."
        ),
    },
    {
        "id": "HTN_Q30",
        "domain": "hypertension",
        "question": "My blood pressure reading was 118 over 76. Is this good?",
        "ground_truth": (
            "A blood pressure of 118/76 mmHg is in the optimal range per ESH 2023 (systolic <120 "
            "mmHg and diastolic <80 mmHg). This is a healthy blood pressure level associated with "
            "low cardiovascular risk. No pharmacological treatment is required. Maintaining a "
            "healthy lifestyle — including regular physical activity, a balanced diet, healthy weight, "
            "and avoiding smoking — is recommended to preserve this level."
        ),
    },
    {
        "id": "HTN_Q31",
        "domain": "hypertension",
        "question": "My home blood pressure monitor showed 185 over 118 and I have a severe headache.",
        "ground_truth": (
            "A blood pressure of 185/118 mmHg combined with a severe headache is a potential "
            "hypertensive emergency and requires immediate medical evaluation. Per ESH 2023, "
            "hypertensive emergencies are defined as severe hypertension (Grade 3, ≥180/120 mmHg) "
            "with acute symptoms suggesting organ damage (such as severe headache, visual disturbance, "
            "chest pain, or neurological symptoms). This is a life-threatening situation requiring "
            "urgent hospital assessment and intravenous antihypertensive therapy."
        ),
    },
    {
        "id": "HTN_Q32",
        "domain": "hypertension",
        "question": "My doctor told me I have Stage 2 hypertension. What does AHA recommend for treatment?",
        "ground_truth": (
            "For Stage 2 hypertension (≥140/90 mmHg per AHA/ACC 2017), guidelines recommend "
            "evaluation by a clinician within 1 month and initiation of combination antihypertensive "
            "drug therapy with two agents of different classes alongside nonpharmacological "
            "interventions. First-line drug classes include thiazide diuretics, ACE inhibitors "
            "or ARBs, and calcium channel blockers. Treatment goals, drug selection, and follow-up "
            "schedule should be individualized based on cardiovascular risk, comorbidities, and "
            "patient tolerability."
        ),
    },

    # ── CHOLESTEROL (Q33–Q48) ──────────────────────────────────────────────────

    {
        "id": "CHOL_Q33",
        "domain": "cholesterol",
        "question": "What LDL-C level is classified as very high per ACC/AHA 2018 guidelines?",
        "ground_truth": (
            "Per ACC/AHA 2018 guidelines, LDL-C levels of 190 mg/dL (4.9 mmol/L) or higher are "
            "classified as severe/very high hypercholesterolaemia and trigger specific management "
            "recommendations. Patients with this LDL-C level aged 20–75 years should receive "
            "maximally tolerated statin therapy regardless of their calculated 10-year ASCVD risk. "
            "Very high-risk ASCVD patients are those with multiple major ASCVD events or one major "
            "event plus high-risk conditions."
        ),
    },
    {
        "id": "CHOL_Q34",
        "domain": "cholesterol",
        "question": "What LDL-C level is classified as optimal per ACC/AHA guidelines?",
        "ground_truth": (
            "ACC/AHA guidelines suggest that optimal total cholesterol levels are approximately "
            "150 mg/dL (3.8 mmol/L), corresponding to an LDL-C level of approximately 100 mg/dL "
            "(2.6 mmol/L). Adult populations with LDL-C in this range manifest low rates of ASCVD. "
            "For very high-risk patients (those with established ASCVD), more aggressive LDL-C "
            "targets below 70 mg/dL (1.8 mmol/L) are recommended."
        ),
    },
    {
        "id": "CHOL_Q35",
        "domain": "cholesterol",
        "question": "What total cholesterol level indicates hypercholesterolaemia per ESC/EAS 2019?",
        "ground_truth": (
            "ACC/AHA guidelines classify LDL-C of 190 mg/dL (4.9 mmol/L) or higher as severe "
            "primary hypercholesterolaemia warranting immediate maximally tolerated statin therapy. "
            "ESC/EAS 2019 defines hypercholesterolaemia as total cholesterol above 5.0 mmol/L "
            "(approximately 190 mg/dL) and considers LDL-C as the primary target of treatment. "
            "At this level, lifestyle intervention alone is typically insufficient and drug therapy "
            "is usually required."
        ),
    },
    {
        "id": "CHOL_Q36",
        "domain": "cholesterol",
        "question": "What LDL-C target is recommended for very high cardiovascular risk patients per ESC/EAS?",
        "ground_truth": (
            "For patients at very high cardiovascular risk (e.g., established ASCVD, diabetes with "
            "organ damage, or CKD), ESC/EAS 2019 recommends an LDL-C reduction of ≥50% from "
            "baseline and an LDL-C target of less than 1.4 mmol/L (<55 mg/dL). For patients who "
            "experience a second vascular event within 2 years while on maximally tolerated statin "
            "therapy, an LDL-C target of less than 1.0 mmol/L (<40 mg/dL) may be considered."
        ),
    },
    {
        "id": "CHOL_Q37",
        "domain": "cholesterol",
        "question": "When is ezetimibe recommended as add-on therapy to statin treatment?",
        "ground_truth": (
            "Ezetimibe is recommended as add-on therapy when LDL-C remains ≥70 mg/dL (1.8 mmol/L) "
            "despite maximally tolerated statin therapy. It provides an additional 15–20% LDL-C "
            "reduction. In very high-risk patients with multiple high-risk clinical factors, "
            "ezetimibe may be added to maximally tolerated statin therapy to help achieve the "
            "recommended LDL-C target of <55 mg/dL. If the target is still not reached, PCSK9 "
            "inhibitors may be considered."
        ),
    },
    {
        "id": "CHOL_Q38",
        "domain": "cholesterol",
        "question": "What statin intensity is recommended for patients with atherosclerotic cardiovascular disease?",
        "ground_truth": (
            "High-intensity statin therapy is recommended for patients with established atherosclerotic "
            "cardiovascular disease (ASCVD). For patients already on a low- or moderate-intensity "
            "statin, the intensity should be increased unless there is a history of intolerance to "
            "high-intensity statins or other factors influencing drug selection (e.g., potential "
            "drug interactions, hepatic or renal dysfunction, frailty). High-intensity statins "
            "(such as atorvastatin 40–80 mg or rosuvastatin 20–40 mg) reduce LDL-C by ≥50%."
        ),
    },
    {
        "id": "CHOL_Q39",
        "domain": "cholesterol",
        "question": "How frequently should lipid panels be monitored in patients on statin therapy?",
        "ground_truth": (
            "ACC guidelines recommend a lipid panel 4 to 12 weeks following initiation of statin "
            "therapy to assess adherence and treatment response. Thereafter, lipid panels should be "
            "performed every 3 to 12 months as clinically indicated. When any modification is made "
            "to LDL-C–lowering therapy (e.g., dose change or addition of a new agent), follow-up "
            "lipid testing is recommended within 4–12 weeks to reassess response."
        ),
    },
    {
        "id": "CHOL_Q40",
        "domain": "cholesterol",
        "question": "What HDL-C level is considered low and associated with increased cardiovascular risk?",
        "ground_truth": (
            "An HDL-C below 1.0 mmol/L (approximately 40 mg/dL) in men or below 1.2 mmol/L "
            "(approximately 46 mg/dL) in women is generally considered low and associated with "
            "increased cardiovascular risk per ESC/EAS guidelines. Low HDL-C is an independent "
            "cardiovascular risk factor and is included in risk stratification models. While elevated "
            "HDL-C up to approximately 2.3 mmol/L (90 mg/dL) can be associated with lower risk, "
            "very high HDL-C does not necessarily confer additional protective benefit."
        ),
    },
    {
        "id": "CHOL_Q41",
        "domain": "cholesterol",
        "question": "What risk factors determine cardiovascular risk category for LDL-C treatment targets per ESC/EAS?",
        "ground_truth": (
            "ESC/EAS 2019 uses total cardiovascular (CV) risk assessment to determine LDL-C "
            "treatment targets. Risk categories (low, moderate, high, very high) are determined "
            "by factors including: established ASCVD, diabetes with organ damage, familial "
            "hypercholesterolaemia, chronic kidney disease, and the SCORE risk model (which "
            "incorporates age, sex, smoking, blood pressure, and total cholesterol). Higher risk "
            "categories have lower LDL-C targets. Baseline LDL-C determines the expected absolute "
            "risk reduction from treatment."
        ),
    },
    {
        "id": "CHOL_Q42",
        "domain": "cholesterol",
        "question": "What LDL-C target is recommended for secondary prevention after a cardiovascular event?",
        "ground_truth": (
            "For secondary prevention in very high-risk patients (those with established ASCVD), "
            "ESC/EAS 2019 recommends an LDL-C reduction of ≥50% from baseline and an LDL-C target "
            "of less than 1.4 mmol/L (<55 mg/dL). For patients who experience a second vascular "
            "event within 2 years despite maximally tolerated statin therapy, an even lower target "
            "of less than 1.0 mmol/L (<40 mg/dL) may be considered. These targets typically require "
            "high-intensity statins, often combined with ezetimibe or PCSK9 inhibitors."
        ),
    },
    {
        "id": "CHOL_Q43",
        "domain": "cholesterol",
        "question": "My LDL cholesterol came back as 215 mg/dL. Is this concerning?",
        "ground_truth": (
            "An LDL-C of 215 mg/dL (approximately 5.6 mmol/L) is significantly elevated and exceeds "
            "the threshold of 190 mg/dL (4.9 mmol/L) that ACC/AHA defines as severe primary "
            "hypercholesterolaemia. At this level, maximally tolerated statin therapy is recommended "
            "for adults aged 20–75 years regardless of calculated 10-year ASCVD risk. Evaluation "
            "for familial hypercholesterolaemia (FH) should also be considered. Lifestyle "
            "modifications alone are insufficient at this level and pharmacological treatment "
            "is typically required."
        ),
    },
    {
        "id": "CHOL_Q44",
        "domain": "cholesterol",
        "question": "My LDL is 148 mg/dL. My doctor mentioned borderline high. What does this mean?",
        "ground_truth": (
            "An LDL-C of 148 mg/dL is above the optimal level of approximately 100 mg/dL but below "
            "the severe threshold of 190 mg/dL. ACC/AHA classifies LDL-C of 130–159 mg/dL as "
            "borderline high. At this level, treatment decisions depend on overall cardiovascular "
            "risk assessed using the Pooled Cohort Equations. Lifestyle modifications including "
            "a heart-healthy diet and regular exercise are the first-line approach. Statin therapy "
            "may be recommended if 10-year ASCVD risk is ≥7.5% or if other risk-enhancing factors "
            "are present."
        ),
    },
    {
        "id": "CHOL_Q45",
        "domain": "cholesterol",
        "question": "My LDL is 92 mg/dL. Is this a healthy level?",
        "ground_truth": (
            "An LDL-C of 92 mg/dL is close to the optimal level of approximately 100 mg/dL (2.6 "
            "mmol/L) referenced in ACC/AHA guidelines, which corresponds to populations with low "
            "rates of ASCVD. For most individuals without established cardiovascular disease or "
            "high-risk conditions, this LDL level is considered healthy. However, for very high-risk "
            "patients with established ASCVD, LDL-C should ideally be below 55 mg/dL per ESC/EAS "
            "or below 70 mg/dL per AHA/ACC. No pharmacological intervention is typically needed "
            "for otherwise healthy individuals at this LDL level."
        ),
    },
    {
        "id": "CHOL_Q46",
        "domain": "cholesterol",
        "question": "My LDL is 165 mg/dL and I had a heart attack two years ago. What do the guidelines say?",
        "ground_truth": (
            "Having had a heart attack places you in the very high-risk ASCVD category. ESC/EAS "
            "2019 recommends an LDL-C target of less than 1.4 mmol/L (<55 mg/dL) for secondary "
            "prevention, requiring a reduction of ≥50% from baseline. For patients who experience "
            "a second vascular event within 2 years on maximally tolerated statin therapy, the "
            "target drops to <40 mg/dL. At an LDL of 165 mg/dL, high-intensity statin therapy "
            "(e.g., atorvastatin 80 mg) is required, potentially combined with ezetimibe or a "
            "PCSK9 inhibitor to reach the target."
        ),
    },
    {
        "id": "CHOL_Q47",
        "domain": "cholesterol",
        "question": "What are the lifestyle changes recommended to lower LDL cholesterol per ACC/AHA guidelines?",
        "ground_truth": (
            "ACC/AHA emphasizes that lifestyle modifications are critical components of ASCVD risk "
            "reduction for all patient groups. These include: adherence to a heart-healthy diet "
            "(reducing saturated and trans fats, increasing fruits, vegetables, and whole grains), "
            "regular aerobic exercise (at least 150 minutes per week of moderate-intensity activity), "
            "avoidance of tobacco products, and maintenance of a healthy body weight. These measures "
            "should be implemented before and alongside pharmacological therapy."
        ),
    },
    {
        "id": "CHOL_Q48",
        "domain": "cholesterol",
        "question": "My HDL cholesterol is 32 mg/dL. My doctor said this is low. What does this mean?",
        "ground_truth": (
            "An HDL-C of 32 mg/dL is significantly below the threshold of 40 mg/dL in men and "
            "50 mg/dL in women that is commonly considered the lower bound of normal. Low HDL-C "
            "is an independent cardiovascular risk factor associated with increased risk of ASCVD. "
            "While there is no specific drug approved to raise HDL-C and reduce CV events, lifestyle "
            "changes such as aerobic exercise, smoking cessation, weight reduction, and moderate "
            "alcohol consumption can modestly increase HDL-C. Managing coexisting CV risk factors "
            "remains the priority."
        ),
    },
]


if __name__ == "__main__":
    print(f"Total questions: {len(RAGAS_QUESTIONS)}")
    by_domain = {}
    for q in RAGAS_QUESTIONS:
        by_domain[q["domain"]] = by_domain.get(q["domain"], 0) + 1
    for d, n in by_domain.items():
        print(f"  {d}: {n} questions")
