from sklearn.model_selection import train_test_split
import json


#load json dataset

with open("training_data.jsonl","r",encoding="utf-8") as file:
    data = []

    for line in file:
        temp = json.loads(line)
        data.append(temp)

train_data, temp_data = train_test_split(
    data, test_size=0.2,random_state=42
)


#second split divide temporary data equally 
val_data,test_data = train_test_split(
    temp_data,test_size=0.50,random_state=42
)


print("Training records:", len(train_data))
print("Validation records:", len(val_data))
print("Testing records:", len(test_data))

save_data = {
    "trainin_new_data": train_data,
    "testing_data":test_data,
    "validation_data":val_data

}
for filename,dataset in save_data.items():
    with open(f"{filename}.jsonl","w",encoding="utf-8") as file1:
        for record in dataset:
            file1.write(json.dumps(record, ensure_ascii=False)+"\n")
print("File created successfully for training,testing,validation")
