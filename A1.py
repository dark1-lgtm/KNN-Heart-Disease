import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("disease_prediction.csv")

print(df.head())
print(df.shape)
print(df.columns)
X = df.drop("disease", axis=1)
Y = df["disease"]
X = pd.get_dummies(X)
print("Features Shape:", X.shape)
print("Target Shape:", Y.shape)
from sklearn.model_selection import train_test_split

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)

print("X Train:", X_train.shape)
print("X Test :", X_test.shape)
print("Y Train:", Y_train.shape)
print("Y Test :", Y_test.shape)

from sklearn.model_selection import train_test_split

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)

print("X Train:", X_train.shape)
print("X Test :", X_test.shape)
print("Y Train:", Y_train.shape)
print("Y Test :", Y_test.shape)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

k_values = [3, 5, 7]

for k in k_values:

    model = KNeighborsClassifier(n_neighbors=k)

    model.fit(X_train, Y_train)

    Y_pred = model.predict(X_test)

    accuracy = accuracy_score(Y_test, Y_pred)

    print(f"k = {k} --> Accuracy = {accuracy:.4f}")
    