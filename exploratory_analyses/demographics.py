import pandas as pd
import numpy as np

file_path = "data/pupil_adhd_data/export/meta.csv"

df = pd.read_csv(file_path)

age_off = []
iq_off = []
female_off = 0
male_off = 0

age_on = []
iq_on = []
female_on = 0
male_on = 0

age_ctrl = []
iq_ctrl = []
female_ctrl = 0
male_ctrl = 0


for index, row in df.iterrows():
    if row["group"] == "off-ADHD":
        age_off.append(row["age"])
        if not pd.isna(row["Full_Scale_IQ"]):
            iq_off.append(row["Full_Scale_IQ"])

        if row["Gender"] == "F":
            female_off += 1
        else:
            male_off += 1

    elif row["group"] == "on-ADHD":
        age_on.append(row["age"])
        iq_on.append(row["Full_Scale_IQ"])

        if row["Gender"] == "F":
            female_on += 1
        else:
            male_on += 1

    elif row["group"] == "Ctrl":
        age_ctrl.append(row["age"])
        iq_ctrl.append(row["Full_Scale_IQ"])

        if row["Gender"] == "F":
            female_ctrl += 1
        else:
            male_ctrl += 1

# print results
print("off-ADHD:")
print("Age (mean, std):", np.mean(age_off), np.std(age_off))
print("IQ (mean, std):", np.mean(iq_off), np.std(iq_off))
print("Gender (female, male):", female_off, male_off)
print("Female (%):", female_off/(female_off+male_off)*100)
print()

print("on-ADHD:")
print("Age (mean, std):", np.mean(age_on), np.std(age_on))
print("IQ (mean, std):", np.mean(iq_on), np.std(iq_on))
print("Gender (female, male):", female_on, male_on)
print("Female (%):", female_on/(female_on+male_on)*100)
print()

print("Control:")
print("Age (mean, std):", np.mean(age_ctrl), np.std(age_ctrl))
print("IQ (mean, std):", np.mean(iq_ctrl), np.std(iq_ctrl))
print("Gender (female, male):", female_ctrl, male_ctrl)
print("Female (%):", female_ctrl/(female_ctrl+male_ctrl)*100)
print()