import pandas as pd

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split


def prepare_data(data, age_median=None, fare_median=None, embarked_mode=None):
    # Делаем копию, чтобы исходные таблицы не менялись.
    data = data.copy()

    # Если значения не переданы, считаем их из обучающих данных.
    if age_median is None:
        age_median = data['Age'].median()
    if fare_median is None:
        fare_median = data['Fare'].median()
    if embarked_mode is None:
        embarked_mode = data['Embarked'].mode()[0]

    # Заполняем пропуски простыми и понятными значениями.
    data['Age'] = data['Age'].fillna(age_median)
    data['Fare'] = data['Fare'].fillna(fare_median)
    data['Embarked'] = data['Embarked'].fillna(embarked_mode)
    data['Cabin'] = data['Cabin'].fillna('Unknown').str[0]

    # Новые признаки помогают модели лучше найти закономерности.
    data['Title'] = data['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
    data['Title'] = data['Title'].replace(
        ['Lady', 'Countess', 'Capt', 'Col', 'Don', 'Dr', 'Major',
         'Rev', 'Sir', 'Jonkheer', 'Dona'],
        'Rare'
    )
    data['Title'] = data['Title'].replace({'Mlle': 'Miss', 'Ms': 'Miss', 'Mme': 'Mrs'})

    data['FamilySize'] = data['SibSp'] + data['Parch'] + 1
    data['IsAlone'] = (data['FamilySize'] == 1).astype(int)

    # Удаляем текстовые столбцы, которые модель не должна использовать как есть.
    data = data.drop(columns=['PassengerId', 'Name', 'Ticket', 'Cabin'])

    # Превращаем категории в числа с помощью отдельных колонок 0 и 1.
    data = pd.get_dummies(data, columns=['Sex', 'Embarked', 'Title'], dtype=int)

    return data


train_raw = pd.read_csv('data/train.csv')
test_raw = pd.read_csv('data/test.csv')

# Сначала делаем feature engineering на всех строках обучающей таблицы.
age_median = train_raw['Age'].median()
fare_median = train_raw['Fare'].median()
embarked_mode = train_raw['Embarked'].mode()[0]

train_prepared = prepare_data(
    train_raw,
    age_median=age_median,
    fare_median=fare_median,
    embarked_mode=embarked_mode
)

X = train_prepared.drop(columns=['Survived'])
y = train_prepared['Survived']

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Сравним два простых и понятных ансамбля.
models = {
    'RandomForest': RandomForestClassifier(
        n_estimators=500,
        max_depth=7,
        min_samples_leaf=2,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1
    ),
    'ExtraTrees': ExtraTreesClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=2,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1
    )
}

print('Результаты проверки моделей:')
best_name = None
best_score = -1
cross_validation = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=cross_validation, scoring='accuracy')
    mean_score = scores.mean()
    print(f'{name}: средняя точность на 5 проверках = {mean_score:.2%}')

    if mean_score > best_score:
        best_score = mean_score
        best_name = name

print(f'\nЛучшая модель по проверке: {best_name}')

# Проверяем лучшую модель ещё раз на отдельной части данных.
best_model = models[best_name]
best_model.fit(X_train, y_train)
validation_predictions = best_model.predict(X_val)
print(f'Точность на отдельной проверке: {accuracy_score(y_val, validation_predictions):.2%}')
print(classification_report(y_val, validation_predictions))

# Обучаем лучшую модель на всех данных и делаем предсказание для test.csv.
passenger_ids = test_raw['PassengerId']
test_prepared = prepare_data(
    test_raw,
    age_median=age_median,
    fare_median=fare_median,
    embarked_mode=embarked_mode
)
test_prepared = test_prepared.reindex(columns=X.columns, fill_value=0)

best_model.fit(X, y)
final_predictions = best_model.predict(test_prepared)

submission = pd.DataFrame({
    'PassengerId': passenger_ids,
    'Survived': final_predictions
})
submission.to_csv('data/submission.csv', index=False)
print('Предсказания сохранены в data/submission.csv')
