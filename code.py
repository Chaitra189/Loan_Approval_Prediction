import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("loan.csv")

print("First 5 Rows:")
print(df.head())

# Fill categorical missing values with mode
df['Gender'] = df['Gender'].fillna(df['Gender'].mode()[0])
df['Married'] = df['Married'].fillna(df['Married'].mode()[0])
df['Dependents'] = df['Dependents'].fillna(df['Dependents'].mode()[0])
df['Self_Employed'] = df['Self_Employed'].fillna(df['Self_Employed'].mode()[0])

# Fill numerical missing values with mean
df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].mean())
df['Loan_Amount_Term'] = df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].mean())

# Fill Credit History with mode
df['Credit_History'] = df['Credit_History'].fillna(df['Credit_History'].mode()[0])

df['Gender'] = df['Gender'].map({
    'Male': 1,
    'Female': 0
})

df['Married'] = df['Married'].map({
    'Yes': 1,
    'No': 0
})

df['Education'] = df['Education'].map({
    'Graduate': 1,
    'Not Graduate': 0
})

df['Self_Employed'] = df['Self_Employed'].map({
    'Yes': 1,
    'No': 0
})

df['Loan_Status'] = df['Loan_Status'].map({
    'Y': 1,
    'N': 0
})

# Handle Dependents column
df['Dependents'] = df['Dependents'].replace('3+', 3)
df['Dependents'] = df['Dependents'].astype(int)

# Property Area encoding
df['Property_Area'] = df['Property_Area'].map({
    'Urban': 2,
    'Semiurban': 1,
    'Rural': 0
})

X = df[['Gender', 'Married', 'Dependents',
        'Education', 'Self_Employed',
        'ApplicantIncome', 'CoapplicantIncome',
        'LoanAmount', 'Loan_Amount_Term',
        'Credit_History', 'Property_Area']]

y = df['Loan_Status']

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5,4))

sns.heatmap(cm, annot=True, fmt='d')

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()

sample = [[1, 1, 1, 1, 0,
           5000, 2000,
           150, 360,
           1, 2]]

prediction = model.predict(sample)

print("\nLoan Prediction:")

if prediction[0] == 1:
    print("Loan Approved")
else:
    print("Loan Rejected")

plt.scatter(df['ApplicantIncome'], df['LoanAmount'])

plt.xlabel("Applicant Income")
plt.ylabel("Loan Amount")
plt.title("Income vs Loan Amount")

plt.show()