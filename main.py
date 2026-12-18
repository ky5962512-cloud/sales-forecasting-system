import pandas as pd
from model import generate_sales_data

data = generate_sales_data()
data.to_csv("sales_data.csv", index=False)

print("Dataset generated successfully!")
print(data.head())
