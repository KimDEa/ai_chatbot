import pandas as pd
import numpy as np
import json
import matplotlib

df = pd.read_csv("/Users/d.h/dev/ai_chatbot/data_file/netflix_titles.csv")

print(df.isnull().sum())
print(df.info())