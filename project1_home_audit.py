# PROJECT 1: Residential Energy Audit — Load Profile Analysis
# Dataset: Home Energy Audit (NYSC Work)
# Author: Ajayi Oreoluwa Ruth

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import os

os.makedirs('outputs', exist_ok=True)

# LOAD DATA 
df = pd.read_excel('data/Enery_Audit_for_a_home.xlsx')

appliances = df.iloc[:26][['Location', 'Appliance/Device', 'Quantity',
                            'Total Load (KW)', 'Hours of Use',
                            'Energy Usage (KWh)']].copy()
appliances['Location'] = appliances['Location'].ffill()
appliances = appliances.dropna(subset=['Appliance/Device']).reset_index(drop=True)
for col in ['Quantity', 'Total Load (KW)', 'Hours of Use', 'Energy Usage (KWh)']:
    appliances[col] = pd.to_numeric(appliances[col], errors='coerce')

print("Appliance inventory:")
print(appliances.to_string(index=False))

# LOAD PROFILE 
total_row = df.iloc[26]
peak_cols = [c for c in df.columns if '-' in str(c) and '.' in str(c)
             and 'Unnamed' not in str(c)][:48]
peak_profile = pd.to_numeric(total_row[peak_cols], errors='coerce').values
time_labels  = [f"{h:02d}:{m:02d}" for h in range(24) for m in [0, 30]]

# KEY METRICS 
peak_load      = float(total_row['Peak Load (KW)'])
base_load      = float(total_row['Base Load(KW)'])
connected_load = float(total_row['Total Load (KW)'])
total_energy   = float(total_row['Energy Usage (KWh)'])
avg_load       = total_energy / 24

load_factor    = avg_load / peak_load
demand_factor  = peak_load / connected_load

print("\n=== KEY ENERGY METRICS ===")
print(f"Connected Load:          {connected_load:.3f} kW")
print(f"Peak Load:               {peak_load:.3f} kW")
print(f"Base Load:               {base_load:.3f} kW")
print(f"Total Daily Energy:      {total_energy:.2f} kWh")
print(f"Average Load (24h):      {avg_load:.3f} kW")
print(f"Load Factor:             {load_factor:.4f}  ({load_factor*100:.1f}%)")
print(f"Demand Factor:           {demand_factor:.4f}")
print(f"\nA load factor of {load_factor:.2f} means the home uses {load_factor*100:.1f}%")
print(f"of its peak capacity on average — typical of residential properties.")

# PLOT 1: 24-HOUR LOAD PROFILE 
fig, ax = plt.subplots(figsize=(14, 5))
x = np.arange(len(time_labels))
ax.fill_between(x, peak_profile, alpha=0.25, color='steelblue')
ax.plot(x, peak_profile, color='steelblue', linewidth=2, label='Peak Load (kW)')
ax.axhline(y=avg_load, color='green', linestyle=':', linewidth=1.5,
           label=f'Average Load ({avg_load:.2f} kW)')
ax.axhline(y=base_load, color='darkorange', linestyle='--', linewidth=1.5,
           label=f'Base Load ({base_load:.2f} kW)')

peak_idx = int(np.nanargmax(peak_profile))
ax.annotate(f'Peak: {peak_profile[peak_idx]:.2f} kW\n{time_labels[peak_idx]}',
            xy=(peak_idx, peak_profile[peak_idx]),
            xytext=(peak_idx + 3, peak_profile[peak_idx] + 0.05),
            arrowprops=dict(arrowstyle='->', color='red'), fontsize=9, color='red')

ax.set_xticks(x[::4])
ax.set_xticklabels(time_labels[::4], rotation=45, ha='right', fontsize=8)
ax.set_xlabel('Time of Day', fontsize=11)
ax.set_ylabel('Load (kW)', fontsize=11)
ax.set_title('24-Hour Residential Load Profile — Energy Audit\nUniversity of Ibadan Area',
             fontsize=13, fontweight='bold')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/p1_load_profile.png', dpi=150, bbox_inches='tight')
plt.show()
print("Plot 1 saved.")

# PLOT 2: ENERGY BY LOCATION 
energy_by_loc = appliances.groupby('Location')['Energy Usage (KWh)'].sum().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(energy_by_loc.index, energy_by_loc.values,
              color=sns.color_palette("muted", len(energy_by_loc)))
for bar, val in zip(bars, energy_by_loc.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.15,
            f'{val:.2f} kWh', ha='center', fontsize=9, fontweight='bold')
ax.set_xlabel('Location', fontsize=11)
ax.set_ylabel('Daily Energy Usage (kWh)', fontsize=11)
ax.set_title('Daily Energy Consumption by Location', fontsize=13, fontweight='bold')
ax.set_xticklabels(energy_by_loc.index, rotation=30, ha='right')
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('outputs/p1_energy_by_location.png', dpi=150, bbox_inches='tight')
plt.show()
print("Plot 2 saved.")

# PLOT 3: TOP APPLIANCES 
top10 = appliances.nlargest(10, 'Energy Usage (KWh)').reset_index(drop=True)
fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.barh(top10['Appliance/Device'], top10['Energy Usage (KWh)'],
               color=sns.color_palette("coolwarm", 10))
for bar, val in zip(bars, top10['Energy Usage (KWh)']):
    ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
            f'{val:.2f} kWh', va='center', fontsize=9)
ax.set_xlabel('Daily Energy Usage (kWh)', fontsize=11)
ax.set_title('Top 10 Appliances by Daily Energy Consumption', fontsize=13, fontweight='bold')
ax.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('outputs/p1_top_appliances.png', dpi=150, bbox_inches='tight')
plt.show()
print("Plot 3 saved.")

# REGRESSION: HOURS OF USE vs ENERGY
reg_data = appliances[['Hours of Use', 'Energy Usage (KWh)']].dropna()
X = reg_data[['Hours of Use']].values
y = reg_data['Energy Usage (KWh)'].values

model = LinearRegression()
model.fit(X, y)
y_pred = model.predict(X)
r2   = r2_score(y, y_pred)
rmse = np.sqrt(mean_squared_error(y, y_pred))

print("\n=== LINEAR REGRESSION: Hours of Use vs Energy ===")
print(f"Equation: Energy (kWh) = {model.coef_[0]:.4f} x Hours + {model.intercept_:.4f}")
print(f"R-squared: {r2:.4f}  |  RMSE: {rmse:.4f} kWh")
print(f"Each extra hour of use adds ~{model.coef_[0]:.3f} kWh per day.")

fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(X, y, color='steelblue', alpha=0.7, label='Actual data', zorder=3)
x_line = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
ax.plot(x_line, model.predict(x_line), color='red', linewidth=2,
        label=f'y = {model.coef_[0]:.3f}x + {model.intercept_:.3f}')
ax.set_xlabel('Hours of Use per Day', fontsize=11)
ax.set_ylabel('Daily Energy Consumption (kWh)', fontsize=11)
ax.set_title(f'Linear Regression: Hours of Use vs Energy Consumption\nR² = {r2:.3f}  |  RMSE = {rmse:.3f} kWh',
             fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/p1_regression.png', dpi=150, bbox_inches='tight')
plt.show()
print("Plot 4 saved.")

# FINAL SUMMARY 
print("\n=== AUDIT SUMMARY ===")
print(f"Appliances audited: {len(appliances)}")
print(f"Total daily energy: {total_energy:.2f} kWh")
print(f"Load factor: {load_factor:.3f}")
print("\nTop 3 consumers:")
for i, row in top10.head(3).iterrows():
    pct = (row['Energy Usage (KWh)'] / total_energy) * 100
    print(f"  {i+1}. {row['Appliance/Device']}: {row['Energy Usage (KWh)']:.2f} kWh ({pct:.1f}%)")
print(f"\nFlattening the load curve could reduce peak demand by "
      f"{peak_load - avg_load:.2f} kW — reducing required generator capacity.")