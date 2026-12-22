import pandas as pd
from pathlib import Path

# Get project directory
BASE_DIR = Path(__file__).resolve().parent

# Load Census dataset
file_path = BASE_DIR / "data" / "2011-IndiaStateDistSbDist-0000.xlsx"

data = pd.read_excel(file_path)

print(data.shape)
print(data.head(10))

#filtering 
print('\n Column name')
print(data.columns.tolist())

filtered_data = data[data["TOT_P"] > 1000000]

print("\n Filtered Data Greater than 1 million")
print(filtered_data[["Name", "TOT_P"]].head(10))

#Groupby 

state_population = data.groupby("State")["TOT_P"].sum()

print("\n State Population")
print(state_population.head(10))
print(state_population.shape[0])

State_info = pd.DataFrame({
    "State": data["State"].dropna().unique(),
    "Region":["Region"+str(i+1)
              for i in range(data["State"].nunique())]
})

merged_data = pd.merge(data, State_info, on="State", how="left")

print("\nMerged Data:")
print(merged_data[["State", "Name", "TOT_P", "Region"]].head(10))


pivot_data = pd.pivot_table(
    data,
    values="P_LIT",
    index="Level",
    aggfunc="mean"
)

print("\nPivot Table:")
print(pivot_data)

output_dir = BASE_DIR / "output"
output_dir.mkdir(exist_ok=True)

cleaned_data = merged_data.drop_duplicates().copy()

csv_path = output_dir / "cleaned_data.csv"
cleaned_data.to_csv(csv_path, index=False)

parquet_path = output_dir / "cleaned_data.parquet"
cleaned_data.to_parquet(parquet_path, index=False)

csv_size = csv_path.stat().st_size
parquet_size = parquet_path.stat().st_size

print("\nExport Completed!")
print("CSV File Size:", csv_size, "bytes")
print("Parquet File Size:", parquet_size, "bytes")
