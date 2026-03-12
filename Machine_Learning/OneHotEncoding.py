from sklearn.preprocessing import OneHotEncoder
city = [["Bareilly"], ["Rampur"], ["jaipur"]]
encoder = OneHotEncoder()
result = encoder.fit_transform(city)
print(result.toarray())


#another example of one hot encoding 

from sklearn.preprocessing import OneHotEncoder
import pandas as pd


example = pd.DataFrame({
    'education': ['Bachelor', 'Master', 'Phd'],
    'experience': [2, 5, 7]
})

# create and fit the encoder; sparse=False returns a dense array
encoder = OneHotEncoder(sparse=False)
ohe_data = encoder.fit_transform(example[['education', 'experience']])

print("encoded array:\n", ohe_data)
print("feature names:\n", encoder.get_feature_names_out(['education', 'experience']))