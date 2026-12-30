import pandas as pd
import json
import pathlib





# create a df
df = pd.read_csv("cleaned_dataset.csv")

training_data = []

for _, row in df.iterrows():
    instruction = "troubleshoot the following IT issues"

    input_text = f"""
Category: {row['Category']}
Issue: {row['Issue']}
Symptoms: {row['Symptoms']}
Severity: {row['Severity']}
"""
    output_text = str(row["Solution Steps"])

    training_data.append({
        "instruction":instruction,
        "input_text" : input_text,
        "output_text":output_text

    })


with open("training_data.jsonl", "w", encoding="utf-8") as file:
    for item in training_data:
        file.write(json.dumps(item, ensure_ascii=False) + "\n")


print("Data has been converted from csv file to json/n")
print("Successfully Completed/n")