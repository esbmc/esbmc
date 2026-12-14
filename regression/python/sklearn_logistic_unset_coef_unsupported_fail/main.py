from sklearn.linear_model import LogisticRegression

clf = LogisticRegression()
assert len(clf.predict([[1.0]])) == 1
