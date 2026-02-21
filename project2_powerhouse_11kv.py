# PROJECT 2: Grid Supply Reliability and Power Quality Analysis
# Dataset: UI Powerhouse 11KV PHCN Incomers — December 2024
# Author: Ajayi Oreoluwa Ruth

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import os

os.makedirs('outputs', exist_ok=True)

# LOAD AND COMBINE ALL SHEETS 
xl = pd.read_excel('data/POWER_HOUSE_11KV.xlsx', sheet_name=None)

frames = []
for sheet, raw in xl.items():
    if sheet in ['31122024', 'Copy of 31122024']:
        # These sheets have good data; use Copy of 31122024 for Dec 31
        if sheet == '31122024':
            continue
    raw.columns = range(len(raw.columns))
    data = raw.iloc[1:].copy()
    data.columns = list(raw.columns)
    df = pd.DataFrame({
        'time_str': data.iloc[:, 0],
        'v1':  pd.to_numeric(data.iloc[:, 1], errors='coerce'),
        'i1':  pd.to_numeric(data.iloc[:, 2], errors='coerce'),
        'pf1': pd.to_numeric(data.iloc[:, 3], errors='coerce'),
        'p1':  pd.to_numeric(data.iloc[:, 4], errors='coerce'),
        'v2':  pd.to_numeric(data.iloc[:, 5], errors='coerce'),
        'i2':  pd.to_numeric(data.iloc[:, 6], errors='coerce'),
        'pf2': pd.to_numeric(data.iloc[:, 7], errors='coerce'),
        'p2':  pd.to_numeric(data.iloc[:, 8], errors='coerce'),
        'sheet': sheet
    })
    # Parse date from sheet name
    s = sheet.replace('Copy of ', '')
    if len(s) == 6:
        date_str = f"20{s[4:6]}-{s[2:4]}-{s[0:2]}"
    else:
        date_str = f"{s[4:8]}-{s[2:4]}-{s[0:2]}"
    df['date'] = pd.to_datetime(date_str, errors='coerce')
    frames.append(df)

df = pd.concat(frames, ignore_index=True)
df = df.dropna(subset=['p1', 'p2']).reset_index(drop=True)

# Filter out obvious data entry errors
df = df[(df['v1'] > 5) & (df['v2'] > 5)]
df = df[(df['pf1'] > 0.5) & (df['pf1'] <= 1.0)]
df = df[(df['pf2'] > 0.5) & (df['pf2'] <= 1.0)]

# Total power from both incomers
df['total_mw'] = df['p1'] + df['p2']

print(f"Total clean readings: {len(df)}")
print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")
print("\nSample data:")
print(df[['date', 'time_str', 'v1', 'pf1', 'p1', 'v2', 'pf2', 'p2', 'total_mw']].head(10).to_string(index=False))

# KEY STATISTICS
print("\n=== GRID SUPPLY STATISTICS ===")
print(f"Incomer 1 — Avg Voltage: {df['v1'].mean():.3f} kV  |  Std: {df['v1'].std():.3f} kV")
print(f"Incomer 2 — Avg Voltage: {df['v2'].mean():.3f} kV  |  Std: {df['v2'].std():.3f} kV")
print(f"Incomer 1 — Avg PF: {df['pf1'].mean():.4f}  |  Min: {df['pf1'].min():.4f}")
print(f"Incomer 2 — Avg PF: {df['pf2'].mean():.4f}  |  Min: {df['pf2'].min():.4f}")
print(f"Total Power — Mean: {df['total_mw'].mean():.3f} MW  |  Max: {df['total_mw'].max():.3f} MW")
print(f"Total Power — Min:  {df['total_mw'].min():.3f} MW")

# PLOT 1: TOTAL POWER PER DAY (time series)
daily = df.groupby('date').agg(
    avg_mw=('total_mw', 'mean'),
    max_mw=('total_mw', 'max'),
    min_mw=('total_mw', 'min'),
    avg_pf1=('pf1', 'mean'),
    avg_pf2=('pf2', 'mean')
).reset_index()

fig, ax = plt.subplots(figsize=(13, 5))
ax.fill_between(daily['date'], daily['min_mw'], daily['max_mw'],
                alpha=0.2, color='steelblue', label='Min-Max Range')
ax.plot(daily['date'], daily['avg_mw'], color='steelblue', linewidth=2,
        marker='o', markersize=5, label='Daily Average Power (MW)')
ax.plot(daily['date'], daily['max_mw'], color='red', linewidth=1,
        linestyle='--', alpha=0.7, label='Daily Peak Power (MW)')

ax.set_xlabel('Date (December 2024)', fontsize=11)
ax.set_ylabel('Total Power (MW)', fontsize=11)
ax.set_title('Grid Power Delivery — UI Powerhouse 11KV Incomers\nDecember 2024',
             fontsize=13, fontweight='bold')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('outputs/p2_daily_power.png', dpi=150, bbox_inches='tight')
plt.show()
print("Plot 1 saved.")

# PLOT 2: POWER FACTOR DISTRIBUTION 
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, col, label, color in zip(axes,
                                  ['pf1', 'pf2'],
                                  ['Incomer 1', 'Incomer 2'],
                                  ['steelblue', 'darkorange']):
    ax.hist(df[col], bins=20, color=color, alpha=0.7, edgecolor='white')
    ax.axvline(df[col].mean(), color='red', linestyle='--', linewidth=1.5,
               label=f'Mean: {df[col].mean():.4f}')
    ax.axvline(0.9, color='green', linestyle=':', linewidth=1.5,
               label='Target PF: 0.90')
    ax.set_xlabel('Power Factor', fontsize=11)
    ax.set_ylabel('Frequency', fontsize=11)
    ax.set_title(f'Power Factor Distribution\n{label}', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/p2_power_factor.png', dpi=150, bbox_inches='tight')
plt.show()
print("Plot 2 saved.")

# PLOT 3: VOLTAGE STABILITY 
fig, ax = plt.subplots(figsize=(13, 4))
ax.plot(df.index, df['v1'], color='steelblue', alpha=0.6, linewidth=0.8, label='Incomer 1 Voltage')
ax.plot(df.index, df['v2'], color='darkorange', alpha=0.6, linewidth=0.8, label='Incomer 2 Voltage')
ax.axhline(y=11.0, color='green', linestyle='--', linewidth=1.5, label='Nominal 11 kV')
ax.axhline(y=11.0 * 1.05, color='red', linestyle=':', linewidth=1, label='+5% Limit (11.55 kV)')
ax.axhline(y=11.0 * 0.95, color='red', linestyle=':', linewidth=1, label='-5% Limit (10.45 kV)')
ax.set_xlabel('Reading Index', fontsize=11)
ax.set_ylabel('Voltage (kV)', fontsize=11)
ax.set_title('Voltage Stability — 11KV PHCN Incomers\nDecember 2024', fontsize=13, fontweight='bold')
ax.legend(fontsize=8, ncol=2)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/p2_voltage_stability.png', dpi=150, bbox_inches='tight')
plt.show()
print("Plot 3 saved.")

# PLOT 4: INCOMER CORRELATION
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(df['p1'], df['p2'], alpha=0.5, color='steelblue', edgecolors='white', s=40)
X = df[['p1']].values
y = df['p2'].values
reg = LinearRegression().fit(X, y)
r2  = r2_score(y, reg.predict(X))
x_line = np.linspace(df['p1'].min(), df['p1'].max(), 100).reshape(-1, 1)
ax.plot(x_line, reg.predict(x_line), color='red', linewidth=2,
        label=f'Linear fit  R² = {r2:.3f}')
ax.set_xlabel('Incomer 1 Power (MW)', fontsize=11)
ax.set_ylabel('Incomer 2 Power (MW)', fontsize=11)
ax.set_title('Load Sharing Between Incomers\nCorrelation Analysis', fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/p2_incomer_correlation.png', dpi=150, bbox_inches='tight')
plt.show()
print("Plot 4 saved.")

# VOLTAGE QUALITY ANALYSIS
upper = 11.0 * 1.05
lower = 11.0 * 0.95

within1 = ((df['v1'] >= lower) & (df['v1'] <= upper)).mean() * 100
within2 = ((df['v2'] >= lower) & (df['v2'] <= upper)).mean() * 100

print("\n=== VOLTAGE QUALITY ANALYSIS ===")
print(f"Acceptable voltage range: {lower:.2f} kV to {upper:.2f} kV (±5% of 11 kV)")
print(f"Incomer 1: {within1:.1f}% of readings within acceptable range")
print(f"Incomer 2: {within2:.1f}% of readings within acceptable range")
print(f"\nIncomer 1 avg PF: {df['pf1'].mean():.4f}")
print(f"Incomer 2 avg PF: {df['pf2'].mean():.4f}")
below_pf1 = (df['pf1'] < 0.9).mean() * 100
below_pf2 = (df['pf2'] < 0.9).mean() * 100
print(f"\n{below_pf1:.1f}% of Incomer 1 readings below recommended PF of 0.90")
print(f"{below_pf2:.1f}% of Incomer 2 readings below recommended PF of 0.90")
print("\nLow power factor increases reactive power demand and reduces grid efficiency.")