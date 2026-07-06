"""
Name: Carlos Aguilar
Email: carlos.aguilar64@stu-mail.hunter.cuny.edu
Resources: NYC Open Data, class notes, Youtube, Textbook for the course
"""
import pandas as pd
import numpy as np

df = pd.read_csv('data/nyc311_raw.csv')

cols = ['unique_key', 'created_date', 'closed_date', 'agency', 'agency_name',
        'complaint_type', 'descriptor', 'location_type', 'incident_zip',
        'city', 'borough', 'status', 'open_data_channel_type']
df = df[cols].copy()

df['created_date'] = pd.to_datetime(df['created_date'])
df['closed_date'] = pd.to_datetime(df['closed_date'])

#feature engineering from created_date
df['hour_of_day'] = df['created_date'].dt.hour
df['day_of_week'] = df['created_date'].dt.day_name()
df['is_weekend'] = (df['created_date'].dt.dayofweek >= 5).astype(int)

#fill missing boroughs/channel with 'Unknown'
df['borough'] = df['borough'].fillna('UNKNOWN')
df['open_data_channel_type'] = df['open_data_channel_type'].fillna('UNKNOWN')

df['resolution_minutes'] = (df['closed_date'] - df['created_date']).dt.total_seconds() / 60

df['is_resolved'] = (df['status'] == 'Closed').astype(int)

top_types = df['complaint_type'].value_counts().nlargest(6).index
df['complaint_type_grp'] = np.where(df['complaint_type'].isin(top_types),
                                     df['complaint_type'], 'Other')

df.to_csv('data/nyc311_clean_full.csv', index=False)

print("Full dataset shape:", df.shape)
print("\nTarget balance (is_resolved):")
print(df['is_resolved'].value_counts(normalize=True))
print("\nComplaint type group counts:")
print(df['complaint_type_grp'].value_counts())
print("\nBorough counts:")
print(df['borough'].value_counts())
print("\nAgency counts:")
print(df['agency'].value_counts())
print("\nResolution time (minutes) for the 29 Closed complaints:")
print(df.loc[df['is_resolved']==1, 'resolution_minutes'].describe())
