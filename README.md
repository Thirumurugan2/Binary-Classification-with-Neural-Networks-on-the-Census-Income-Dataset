# Binary-Classification-with-Neural-Networks-on-the-Census-Income-Dataset
1. Import libraries
Code cell 3
Cell 3 of 28
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import gdown
2. Reproducibility and device
Cell 4 of 28
2. Reproducibility and device
Code cell 5
Cell 5 of 28
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
3. Download and load the dataset
Cell 6 of 28
3. Download and load the dataset
The CSV is downloaded from the supplied Google Drive file. If automatic downloading is unavailable, download income.csv manually and place it in the notebook's working directory.
Code cell 7
Cell 7 of 28
DATASET_ID = "1ay5vOv2YiOwjKIWnXFT6sptW0gqew0oa"
DATASET_PATH = "income.csv"

if not os.path.exists(DATASET_PATH):
    gdown.download(id=DATASET_ID, output=DATASET_PATH, quiet=False)

df = pd.read_csv(DATASET_PATH)
print("Dataset shape:", df.shape)
display(df.head())
print("\\nColumns:", df.columns.tolist())
4. Data cleaning and label identification
Cell 8 of 28
4. Data cleaning and label identification
The code handles common variations in column names and income labels. It expects the target to represent the two income classes.
Code cell 9
Cell 9 of 28
# Clean column names and whitespace in text fields
df.columns = [str(c).strip().lower().replace("-", "_").replace(" ", "_") for c in df.columns]
for col in df.select_dtypes(include=["object"]).columns:
    df[col] = df[col].str.strip()
    df[col] = df[col].replace({"?": np.nan, "": np.nan})

# Find the target column
possible_targets = ["income", "salary", "class", "target", "income_bracket"]
target_col = next((c for c in possible_targets if c in df.columns), None)
if target_col is None:
    raise ValueError(f"Could not identify the income label. Available columns: {df.columns.tolist()}")

df = df.dropna(subset=[target_col]).copy()

# Normalize common Census Income label formats
target_text = df[target_col].astype(str).str.strip().str.replace(".", "", regex=False)
target_map = {
    "<=50K": 0, ">50K": 1,
    "<=50k": 0, ">50k": 1,
    "0": 0, "1": 1
}
if set(target_text.unique()).issubset(set(target_map)):
    y = target_text.map(target_map).astype("int64").to_numpy()
else:
    encoder = LabelEncoder()
    y = encoder.fit_transform(target_text).astype("int64")
    print("Target classes:", dict(zip(encoder.classes_, encoder.transform(encoder.classes_))))

X = df.drop(columns=[target_col]).copy()

# Remove columns that are entirely empty
X = X.dropna(axis=1, how="all")

# Convert numeric-looking object columns to numeric when most values parse
for col in X.columns:
    if X[col].dtype == "object":
        converted = pd.to_numeric(X[col], errors="coerce")
        if converted.notna().mean() > 0.90:
            X[col] = converted

print("Features:", X.shape[1])
print("Target distribution:", pd.Series(y).value_counts().sort_index().to_dict())
5. Separate categorical and continuous columns
Cell 10 of 28
5. Separate categorical and continuous columns
Categorical columns are encoded as integer IDs for embeddings. Continuous columns are converted to numeric values and standardized.
Code cell 11
Cell 11 of 28
categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
continuous_cols = X.select_dtypes(include=[np.number]).columns.tolist()

# Fill missing values
for col in categorical_cols:
    X[col] = X[col].fillna("Unknown").astype(str)

for col in continuous_cols:
    X[col] = pd.to_numeric(X[col], errors="coerce")
    X[col] = X[col].fillna(X[col].median())

print("Categorical columns:", categorical_cols)
print("Continuous columns:", continuous_cols)
6. Encode features and create arrays
Cell 12 of 28
6. Encode features and create arrays
Categorical encoders reserve index 0 for unknown values. Continuous features are standardized. The split is exactly 25,000 training rows and 5,000 test rows, as required.
Code cell 13
Cell 13 of 28
if len(X) != 30000:
    raise ValueError(f"Expected 30,000 usable rows after removing missing labels, but found {len(X)}.")

# Split row indices first, so preprocessing is fitted on training data only
indices = np.arange(len(X))
train_idx, test_idx = train_test_split(
    indices, train_size=25000, test_size=5000, random_state=SEED, stratify=y
)

# Encode categorical features using training categories only
cat_arrays = []
embedding_sizes = []
for col in categorical_cols:
    train_values = X.iloc[train_idx][col].astype(str)
    categories = pd.Index(train_values.unique())
    mapping = {value: i + 1 for i, value in enumerate(categories)}
    encoded = X[col].astype(str).map(mapping).fillna(0).astype("int64").to_numpy()
    cat_arrays.append(encoded)
    embedding_sizes.append((len(mapping) + 1, min(50, (len(mapping) + 2) // 2)))

if cat_arrays:
    X_cat = np.stack(cat_arrays, axis=1).astype("int64")
else:
    X_cat = np.zeros((len(X), 0), dtype="int64")

# Standardize continuous values using training split only
if continuous_cols:
    scaler = StandardScaler()
    scaler.fit(X.iloc[train_idx][continuous_cols].to_numpy(dtype=np.float32))
    X_cont = scaler.transform(X[continuous_cols].to_numpy(dtype=np.float32)).astype("float32")
else:
    scaler = None
    X_cont = np.zeros((len(X), 0), dtype="float32")

X_cat_train, X_cat_test = X_cat[train_idx], X_cat[test_idx]
X_cont_train, X_cont_test = X_cont[train_idx], X_cont[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

print("Categorical array:", X_cat.shape)
print("Continuous array:", X_cont.shape)
print("Training rows:", len(y_train), "| Test rows:", len(y_test))
7. Convert arrays to PyTorch tensors
Cell 14 of 28
7. Convert arrays to PyTorch tensors
Code cell 15
Cell 15 of 28
X_cat_train_t = torch.tensor(X_cat_train, dtype=torch.long)
X_cat_test_t = torch.tensor(X_cat_test, dtype=torch.long)
X_cont_train_t = torch.tensor(X_cont_train, dtype=torch.float32)
X_cont_test_t = torch.tensor(X_cont_test, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.long)
y_test_t = torch.tensor(y_test, dtype=torch.long)

train_dataset = TensorDataset(X_cat_train_t, X_cont_train_t, y_train_t)
test_dataset = TensorDataset(X_cat_test_t, X_cont_test_t, y_test_t)

train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False)
8. Define the TabularModel
Cell 16 of 28
8. Define the TabularModel
Each categorical feature has an embedding. Continuous features pass through batch normalization. The combined representation is passed through one hidden layer containing 50 neurons, ReLU activation, dropout (p=0.4), and a two-class output layer.
Code cell 17
Cell 17 of 28
class TabularModel(nn.Module):
    def __init__(self, embedding_sizes, n_continuous, hidden_size=50, dropout_p=0.4, n_classes=2):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(cardinality, embedding_dim)
            for cardinality, embedding_dim in embedding_sizes
        ])
        self.n_continuous = n_continuous
        self.cont_bn = nn.BatchNorm1d(n_continuous) if n_continuous > 0 else None

        n_embeddings = sum(embedding_dim for _, embedding_dim in embedding_sizes)
        input_size = n_embeddings + n_continuous

        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_size, n_classes)
        )

    def forward(self, x_cat, x_cont):
        parts = []
        if len(self.embeddings) > 0:
            embedded = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
            parts.append(torch.cat(embedded, dim=1))
        if self.n_continuous > 0:
            parts.append(self.cont_bn(x_cont))
        x = torch.cat(parts, dim=1)
        return self.network(x)

model = TabularModel(
    embedding_sizes=embedding_sizes,
    n_continuous=len(continuous_cols),
    hidden_size=50,
    dropout_p=0.4
).to(device)

print(model)
9. Configure loss function and optimizer
Cell 18 of 28
9. Configure loss function and optimizer
Code cell 19
Cell 19 of 28
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
10. Train for 300 epochs
Cell 20 of 28
10. Train for 300 epochs
Code cell 21
Cell 21 of 28
EPOCHS = 300
history = {"train_loss": [], "train_accuracy": []}

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for cat_batch, cont_batch, labels in train_loader:
        cat_batch = cat_batch.to(device)
        cont_batch = cont_batch.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(cat_batch, cont_batch)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        predictions = logits.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    epoch_loss = total_loss / total
    epoch_accuracy = correct / total
    history["train_loss"].append(epoch_loss)
    history["train_accuracy"].append(epoch_accuracy)

    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f"Epoch [{epoch+1:03d}/{EPOCHS}] "
              f"Loss: {epoch_loss:.4f} | Accuracy: {epoch_accuracy:.4f}")
11. Evaluate on the test set
Cell 22 of 28
11. Evaluate on the test set
The final test loss and accuracy are calculated using the held-out 5,000 records.
Code cell 23
Cell 23 of 28
model.eval()
test_loss_sum = 0.0
test_predictions = []
test_targets = []

with torch.no_grad():
    for cat_batch, cont_batch, labels in test_loader:
        cat_batch = cat_batch.to(device)
        cont_batch = cont_batch.to(device)
        labels_device = labels.to(device)

        logits = model(cat_batch, cont_batch)
        loss = criterion(logits, labels_device)

        test_loss_sum += loss.item() * labels.size(0)
        test_predictions.extend(logits.argmax(dim=1).cpu().numpy())
        test_targets.extend(labels.numpy())

test_loss = test_loss_sum / len(test_dataset)
test_accuracy = accuracy_score(test_targets, test_predictions)

print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
print("\\nClassification Report:")
print(classification_report(test_targets, test_predictions, zero_division=0))
print("Confusion Matrix:")
print(confusion_matrix(test_targets, test_predictions))
12. Optional: Predict income for a new person
Cell 24 of 28
12. Optional: Predict income for a new person
Enter values using the original dataset's feature names. Unspecified categorical values are treated as unknown, and unspecified continuous values are filled with the training median.
Code cell 25
Cell 25 of 28
def predict_income(user_data):
    row_cat = []
    for col in categorical_cols:
        value = str(user_data.get(col, "Unknown"))
        train_values = X.iloc[train_idx][col].astype(str)
        categories = pd.Index(train_values.unique())
        mapping = {v: i + 1 for i, v in enumerate(categories)}
        row_cat.append(mapping.get(value, 0))

    row_cont = []
    for col in continuous_cols:
        value = user_data.get(col, X.iloc[train_idx][col].median())
        row_cont.append(float(value))

    cat_tensor = torch.tensor([row_cat], dtype=torch.long, device=device)
    cont_values = np.array([row_cont], dtype=np.float32)
    if scaler is not None:
        cont_values = scaler.transform(cont_values).astype("float32")
    cont_tensor = torch.tensor(cont_values, dtype=torch.float32, device=device)

    model.eval()
    with torch.no_grad():
        logits = model(cat_tensor, cont_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        predicted_class = int(torch.argmax(probabilities).item())

    class_names = {0: "<=50K", 1: ">50K"}
    return {
        "prediction": class_names[predicted_class],
        "probability_<=50K": float(probabilities[0].item()),
        "probability_>50K": float(probabilities[1].item())
    }

# Example: replace keys/values with the exact feature names and valid categories in your CSV.
example_person = {
    "age": 35,
    "education": "Bachelors",
    "marital_status": "Married-civ-spouse",
    "hours_per_week": 40
}

# Run after checking that these feature names match your dataset:
# print(predict_income(example_person))
13. Save the trained model
Cell 26 of 28
13. Save the trained model
The model weights are saved locally. This file can optionally be committed to the repository if you want to preserve the trained model.
Code cell 27
Cell 27 of 28
torch.save(model.state_dict(), "census_income_model.pth")
print("Model saved as census_income_model.pth")
