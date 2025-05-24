# Please write your code for the best performing system here ...

# Imports
pip install huggingface_hub[hf_xet]
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
import torch
from transformers import BertTokenizerFast, BertModel
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score
import torch.nn as nn
import gc
from google.colab import files

# Load dataset
uploaded = files.upload()
df = pd.read_csv("/content/Hazards_LABELLED_TRAIN.csv")
df['text_combined'] = df['title'] + ' ' + df['text']

# Encode labels
hazard_encoder = LabelEncoder()
product_encoder = LabelEncoder()
df['hazard_label'] = hazard_encoder.fit_transform(df['hazard-type'])
df['product_label'] = product_encoder.fit_transform(df['product-category'])

# Train-validation split
train_texts, val_texts, train_hazards, val_hazards, train_products, val_products = train_test_split(
    df['text_combined'].tolist(),
    df['hazard_label'].tolist(),
    df['product_label'].tolist(),
    test_size=0.2,
    random_state=42
)

# Dataset class
class HazardDataset(Dataset):
    def __init__(self, texts, hazard_labels, product_labels, tokenizer, max_len=256):
        self.texts = texts
        self.hazard_labels = hazard_labels
        self.product_labels = product_labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        inputs = self.tokenizer(
            self.texts[idx],
            padding='max_length',
            truncation=True,
            max_length=self.max_len,
            return_tensors='pt'
        )
        return {
            'input_ids': inputs['input_ids'].squeeze(),
            'attention_mask': inputs['attention_mask'].squeeze(),
            'hazard_label': torch.tensor(self.hazard_labels[idx], dtype=torch.long),
            'product_label': torch.tensor(self.product_labels[idx], dtype=torch.long)
        }

# Tokenizer and Dataset
tokenizer = BertTokenizerFast.from_pretrained('bert-base-uncased')
train_dataset = HazardDataset(train_texts, train_hazards, train_products, tokenizer)
val_dataset = HazardDataset(val_texts, val_hazards, val_products, tokenizer)

# Model definition
def get_model():
    class MultiTaskBERT(nn.Module):
        def __init__(self, num_hazards, num_products):
            super().__init__()
            self.bert = BertModel.from_pretrained("bert-base-uncased")
            self.dropout = nn.Dropout(0.3)
            self.hazard_classifier = nn.Linear(768, num_hazards)
            self.product_classifier = nn.Linear(768, num_products)

        def forward(self, input_ids, attention_mask):
            outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
            pooled = self.dropout(outputs.pooler_output)
            return self.hazard_classifier(pooled), self.product_classifier(pooled)

    return MultiTaskBERT(len(hazard_encoder.classes_), len(product_encoder.classes_))

# Train function
def train(model, train_dataset, val_dataset, epochs=4, batch_size=8, lr=2e-5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    # Class Weights
    hazard_weights = compute_class_weight('balanced', classes=np.unique(train_hazards), y=train_hazards)
    product_weights = compute_class_weight('balanced', classes=np.unique(train_products), y=train_products)
    loss_fn_hazard = nn.CrossEntropyLoss(weight=torch.tensor(hazard_weights, dtype=torch.float).to(device))
    loss_fn_product = nn.CrossEntropyLoss(weight=torch.tensor(product_weights, dtype=torch.float).to(device))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            mask = batch['attention_mask'].to(device)
            hazard_labels = batch['hazard_label'].to(device)
            product_labels = batch['product_label'].to(device)

            optimizer.zero_grad()
            hazard_logits, product_logits = model(input_ids, mask)
            loss = loss_fn_hazard(hazard_logits, hazard_labels) + loss_fn_product(product_logits, product_labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch+1}: Training loss = {total_loss/len(train_loader):.4f}")

        # Evaluation
        model.eval()
        pred_hazard, true_hazard = [], []
        pred_product, true_product = [], []
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                mask = batch['attention_mask'].to(device)
                hazard_labels = batch['hazard_label'].to(device)
                product_labels = batch['product_label'].to(device)

                hazard_logits, product_logits = model(input_ids, mask)

                pred_hazard.extend(hazard_logits.argmax(dim=1).cpu().numpy())
                pred_product.extend(product_logits.argmax(dim=1).cpu().numpy())
                true_hazard.extend(hazard_labels.cpu().numpy())
                true_product.extend(product_labels.cpu().numpy())

        f1_h = f1_score(true_hazard, pred_hazard, average='macro')
        f1_p = f1_score(true_product, pred_product, average='macro')
        print(f"Validation Macro F1 - Hazard: {f1_h:.4f}, Product: {f1_p:.4f}")

        # Save best model
        torch.save(model.state_dict(), f"model_epoch_{epoch+1}_f1h_{f1_h:.4f}_f1p_{f1_p:.4f}.pt")

        gc.collect()
        torch.cuda.empty_cache()

# Instantiate and train
model = get_model()
train(model, train_dataset, val_dataset)

# Load test set and prepare submission
test_df = pd.read_csv("Hazards_TEST.csv")
test_df['text_combined'] = test_df['title'] + ' ' + test_df['text']
test_dataset = HazardDataset(test_df['text_combined'].tolist(), [0]*len(test_df), [0]*len(test_df), tokenizer)
test_loader = DataLoader(test_dataset, batch_size=8)

# Load best model checkpoint (change filename as needed)
model.load_state_dict(torch.load("model_epoch_4_f1h_0.7452_f1p_0.6689.pt", map_location=torch.device('cuda' if torch.cuda.is_available() else 'cpu')))
model.eval()
model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))

hazard_preds, product_preds = [], []
with torch.no_grad():
    for batch in test_loader:
        input_ids = batch['input_ids'].to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        mask = batch['attention_mask'].to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))

        h_logits, p_logits = model(input_ids, mask)
        hazard_preds.extend(h_logits.argmax(dim=1).cpu().numpy())
        product_preds.extend(p_logits.argmax(dim=1).cpu().numpy())

# Create submission file
test_df['hazard'] = hazard_encoder.inverse_transform(hazard_preds)
test_df['product'] = product_encoder.inverse_transform(product_preds)
submission = test_df[['id', 'hazard', 'product']]
submission.to_csv("preds.csv", index=False)
print("preds.csv saved")
