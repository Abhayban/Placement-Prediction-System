import pandas as pd
import numpy as np

df = pd.read_csv("your_data.csv")

def generate_data(base_df, target_size, noise_scale=1.0):
    synthetic = []

    for _ in range(target_size):
        row = base_df.sample(1).iloc[0].copy()

        for col in base_df.columns:
            if col == "filename":
                continue

            # CGPA (continuous)
            if col == "CGPA":
                row[col] = np.clip(row[col] + np.random.normal(0, 0.2 * noise_scale), 6, 10)

            # Package (continuous target)
            elif col == "Package":
                row[col] = max(6, row[col] + np.random.normal(0, 3 * noise_scale))

            # Skills (0–10)
            else:
                row[col] = int(np.clip(
                    row[col] + np.random.randint(-2, 3),
                    0, 10
                ))

        synthetic.append(row)

    return pd.DataFrame(synthetic)

# Step 1: 12 → 50
df_50 = generate_data(df,50 , noise_scale=1.0)

# Step 2: 50 → 200
df_200 = generate_data(df_50, 200, noise_scale=0.8)

# Step 3: 200 → 500
df_500 = generate_data(df_200, 500, noise_scale=0.6)

# Step 4: 500 → 1000
df_1000 = generate_data(df_500, 1000, noise_scale=0.5)

df_50 = df_50.round({"CGPA": 2, "Package": 2})
df_200 = df_200.round({"CGPA": 2, "Package": 2})
df_500 = df_500.round({"CGPA": 2, "Package": 2})
df_1000 = df_1000.round({"CGPA": 2, "Package": 2})

# Save all
df_50.to_csv("data_50.csv", index=False)
df_200.to_csv("data_200.csv", index=False)
df_500.to_csv("data_500.csv", index=False)
df_1000.to_csv("df_1000.csv", index=False)

print("All datasets generated!")