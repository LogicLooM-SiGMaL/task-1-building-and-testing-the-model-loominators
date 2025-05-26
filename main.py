# Please write your code for the best performing system here ...

# Install required packages
!pip install transformers -q
!pip install datasets -q


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from transformers import DistilBertTokenizerFast
import torch
from google.colab import files



uploaded = files.upload()

# Load data
df = pd.read_csv("/content/Hazards_LABELLED_TRAIN.csv")

# Combine title and text
df['text_combined'] = df['title'].fillna('') + ' ' + df['text'].fillna('')

# Encode target labels
hazard_encoder = LabelEncoder()
product_encoder = LabelEncoder()
df['hazard_label'] = hazard_encoder.fit_transform(df['hazard-type'])
df['product_label'] = product_encoder.fit_transform(df['product-category'])


from torch.utils.data import Dataset

tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

class HazardDataset(Dataset):
    def __init__(self, texts, hazard_labels, product_labels, tokenizer, max_len=128):
        self.encodings = tokenizer(texts, truncation=True, padding=True, max_length=max_len)
        self.hazard_labels = hazard_labels
        self.product_labels = product_labels

    def __getitem__(self, idx):
        return {
            'input_ids': torch.tensor(self.encodings['input_ids'][idx]),
            'attention_mask': torch.tensor(self.encodings['attention_mask'][idx]),
            'hazard_label': torch.tensor(self.hazard_labels[idx]),
            'product_label': torch.tensor(self.product_labels[idx])
        }

    def __len__(self):
        return len(self.hazard_labels)

# Train-test split
train_texts, val_texts, train_hazard, val_hazard, train_product, val_product = train_test_split(
    df['text_combined'].tolist(),
    df['hazard_label'].tolist(),
    df['product_label'].tolist(),
    test_size=0.15,
    stratify=df['hazard_label'],  # helps balance classes
    random_state=42
)

train_dataset = HazardDataset(train_texts, train_hazard, train_product, tokenizer)
val_dataset = HazardDataset(val_texts, val_hazard, val_product, tokenizer)



import torch.nn as nn
from transformers import DistilBertModel

class MultiTaskDistilBERT(nn.Module):
    def __init__(self, hazard_classes, product_classes):
        super().__init__()
        self.bert = DistilBertModel.from_pretrained("distilbert-base-uncased")
        self.dropout = nn.Dropout(0.3)
        self.hazard_out = nn.Linear(768, hazard_classes)
        self.product_out = nn.Linear(768, product_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.dropout(outputs.last_hidden_state[:, 0])
        return self.hazard_out(pooled), self.product_out(pooled)



from torch.utils.data import DataLoader
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=8)

model = MultiTaskDistilBERT(
    hazard_classes=len(hazard_encoder.classes_),
    product_classes=len(product_encoder.classes_)
).to(device)

# Compute class weights
hazard_weights = compute_class_weight('balanced', classes=np.unique(train_hazard), y=train_hazard)
product_weights = compute_class_weight('balanced', classes=np.unique(train_product), y=train_product)

loss_fn_hazard = nn.CrossEntropyLoss(weight=torch.tensor(hazard_weights, dtype=torch.float).to(device))
loss_fn_product = nn.CrossEntropyLoss(weight=torch.tensor(product_weights, dtype=torch.float).to(device))

optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)


epochs = 6
for epoch in range(epochs):
    model.train()
    total_loss = 0

    for batch in train_loader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        hazard_labels = batch['hazard_label'].to(device)
        product_labels = batch['product_label'].to(device)

        optimizer.zero_grad()
        hazard_logits, product_logits = model(input_ids, attention_mask)
        loss = (
            loss_fn_hazard(hazard_logits, hazard_labels) +
            loss_fn_product(product_logits, product_labels)
        )
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch+1}: Train Loss = {total_loss / len(train_loader):.4f}")

    # Evaluation
    model.eval()
    hazard_true, hazard_pred = [], []
    product_true, product_pred = [], []

    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            hazard_labels = batch['hazard_label'].to(device)
            product_labels = batch['product_label'].to(device)

            hazard_logits, product_logits = model(input_ids, attention_mask)
            hazard_preds = torch.argmax(hazard_logits, dim=1)
            product_preds = torch.argmax(product_logits, dim=1)

            hazard_true.extend(hazard_labels.cpu().numpy())
            product_true.extend(product_labels.cpu().numpy())
            hazard_pred.extend(hazard_preds.cpu().numpy())
            product_pred.extend(product_preds.cpu().numpy())

    f1_hazard = f1_score(hazard_true, hazard_pred, average='macro')
    f1_product = f1_score(product_true, product_pred, average='macro')
    print(f"Validation Macro F1 - Hazard: {f1_hazard:.4f}, Product: {f1_product:.4f}")

    # Save model
    torch.save(model.state_dict(), f"distilbert_epoch{epoch+1}_f1h{f1_hazard:.4f}_f1p{f1_product:.4f}.pt")

    # Free memory
    torch.cuda.empty_cache()


import os

# Load test CSV
test_df = pd.read_csv("/content/Hazards_UNLABELLED_TEST.csv")
test_df['text_combined'] = test_df['title'].fillna('') + ' ' + test_df['text'].fillna('')

# Prepare test dataset
test_dataset = HazardDataset(test_df['text_combined'].tolist(), [0]*len(test_df), [0]*len(test_df), tokenizer)
test_loader = DataLoader(test_dataset, batch_size=8)

# Find the latest saved model file
model_files = [f for f in os.listdir() if f.endswith(".pt")]
assert model_files, "No model checkpoint (.pt file) found in the current directory!"

model_files.sort(key=lambda x: int(x.split("_")[1].replace("epoch", "")))
best_model_file = model_files[-1]
print(f"Loading model: {best_model_file}")
model.load_state_dict(torch.load(best_model_file))
model.eval()

hazard_preds, product_preds = [], []

with torch.no_grad():
    for batch in test_loader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        h_logits, p_logits = model(input_ids, attention_mask)
        hazard_preds.extend(h_logits.argmax(dim=1).cpu().numpy())
        product_preds.extend(p_logits.argmax(dim=1).cpu().numpy())

test_df['hazard'] = hazard_encoder.inverse_transform(hazard_preds)
test_df['product'] = product_encoder.inverse_transform(product_preds)

# Save submission
submission = test_df[['id', 'hazard', 'product']]
submission.to_csv("submission_preds.csv", index=False)
print("Saved submission_preds.csv")
