import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

# Загружаем датасет
data = pd.read_csv("spam_dataset.csv")

# Разделяем данные
X = data["text"]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Создаём ML-модель
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Обучение
model.fit(X_train, y_train)

# Проверка качества
predictions = model.predict(X_test)
print(classification_report(y_test, predictions))

# Проверка нового сообщения
message = ["Congratulations! You won a prize. Click this link!"]
result = model.predict(message)

print("Результат:", result[0])
