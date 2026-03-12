# Supervised Logistic Regression exampple
from sklearn.linear_model import LogisticRegression
X = [[10],[20],[30],[80]]
Y = [0,0,1,0]

model = LogisticRegression()
model.fit(X,Y)

print(model.predict([[40]]))




# Supervised Logistic Regression  another example
from sklearn.linear_model import LinearRegression

# Sample data: features and labels
hours = [[1], [2], [3], [4]]
marks = [20, 40, 60, 80]

# Create and train the model
model = LinearRegression()
model.fit(hours, marks)

new_hours = [[5]]
# Make predictions
predicted_marks = model.predict(new_hours)
print("Predicted marks for 5 hours:", predicted_marks[0])
