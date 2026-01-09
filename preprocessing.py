import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif

def load_and_preprocess_data():
    train_df = pd.read_csv('data/kdd_train.csv')
    test_df = pd.read_csv('data/kdd_test.csv')

    def preprocess(df):
        df = df.copy()
        for col in ['protocol_type', 'service', 'flag']:
            df[col] = LabelEncoder().fit_transform(df[col])
        df['labels'] = df['labels'].apply(lambda x: 0 if x == 'normal' else 1)
        X = df.drop('labels', axis=1)
        y = df['labels']
        X = SelectKBest(score_func=f_classif, k=20).fit_transform(X, y)
        X = StandardScaler().fit_transform(X)
        return X, y

    X_train, y_train = preprocess(train_df)
    X_test, y_test = preprocess(test_df)
    return X_train, y_train, X_test, y_test