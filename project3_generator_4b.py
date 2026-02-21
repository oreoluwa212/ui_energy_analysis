# PROJECT 3: Generator Load Characterisation and Thermal Performance Analysis
# Dataset: Generator 4b — University of Ibadan (April 2013 to Feb 2015)
# Author: Ajayi Oreoluwa Ruth

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import os

os.makedirs('outputs', exist_ok=True)

# LOAD AND CLEAN DATA
raw = pd.read_excel('data/GENERATOR_4b.xlsx', sheet_name='GEN 4b')

# Forward fill dates
raw['DATE'] = raw['DATE'].ffill()

# Convert numeric columns
for col in ['KW', 'K.V.A', 'P.F', 'COOL TEMP(oC', 'HOURS', 'AMP', 'OIL PRESS']:
    raw[col] = pd.to_numeric(raw[col], errors='coerce')

# Remove outliers — keep realistic generator operating ranges
df = raw[
    (raw['KW'] > 0) & (raw['KW'] <= 1500) &
    (raw['P.F'] >= 0.7) & (raw['P.F'] <= 1.0) &
    (raw['COOL TEMP(oC'] >= 40) & (raw['COOL TEMP(oC'] <= 120) &
    (raw['K.V.A'] > 0)
].copy().reset_index(drop=True)

# Parse dates properly
df['date_parsed'] = pd.to_datetime(df['DATE'], dayfirst=True, errors='coerce')
df = df.dropna(subset=['KW', 'P.F', 'K.V.A', 'COOL TEMP(oC']).reset_index(drop=True)

print(f"Clean readings: {len(df)} of {len(raw)}")
print(f"Date range: {df['date_parsed'].min().date()} to {df['date_parsed'].max().date()}")
print("\nSample data:")
print(df[['DATE', 'TIME', 'KW', 'K.V.A', 'P.F', 'COOL TEMP(oC', 'HOURS']].head(10).to_string(index=False))

# KEY STATISTICS
print("\n=== GENERATOR OPERATING STATISTICS ===")
print(f"KW output  — Mean: {df['KW'].mean():.1f}  |  Max: {df['KW'].max():.1f}  |  Std: {df['KW'].std():.1f}")
print(f"KVA output — Mean: {df['K.V.A'].mean():.1f}  |  Max: {df['K.V.A'].max():.1f}")
print(f"Power Factor — Mean: {df['P.F'].mean():.4f}  |  Min: {df['P.F'].min():.3f}  |  Max: {df['P.F'].max():.3f}")
print(f"Cooling Temp — Mean: {df['COOL TEMP(oC'].mean():.1f}°C  |  Max: {df['COOL TEMP(oC'].max():.1f}°C")

# Power factor verification: PF = KW / KVA
df['pf_computed'] = df['KW'] / df['K.V.A']
pf_error = np.abs(df['P.F'] - df['pf_computed']).mean()
print(f"\nData Validation — Mean error between recorded PF and KW/KVA: {pf_error:.4f}")
print("(Values close to 0 confirm data integrity.)")

# PLOT 1: KW OUTPUT DISTRIBUTION
fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(df['KW'], bins=30, color='steelblue', alpha=0.8, edgecolor='white')
ax.axvline(df['KW'].mean(), color='red', linestyle='--', linewidth=2,
           label=f'Mean: {df["KW"].mean():.1f} kW')
ax.axvline(df['KW'].median(), color='green', linestyle=':', linewidth=2,
           label=f'Median: {df["KW"].median():.1f} kW')
ax.set_xlabel('Active Power Output (kW)', fontsize=11)
ax.set_ylabel('Frequency', fontsize=11)
ax.set_title('Generator 4b — Active Power Output Distribution\nUniversity of Ibadan (2013-2015)',
             fontsize=13, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/p3_kw_distribution.png', dpi=150, bbox_inches='tight')
plt.show()
print("Plot 1 saved.")

# PLOT 2: KW vs KVA (power factor geometry)
# This visualises the power triangle: KW = KVA * cos(theta)
fig, ax = plt.subplots(figsize=(8, 6))
sc = ax.scatter(df['K.V.A'], df['KW'], c=df['P.F'], cmap='RdYlGn',
                alpha=0.5, s=20)
plt.colorbar(sc, ax=ax, label='Power Factor')

# Draw PF reference lines
for pf_val, style in [(1.0, '-'), (0.95, '--'), (0.90, ':'), (0.85, '-.')]:
    kva_line = np.linspace(0, df['K.V.A'].max(), 100)
    ax.plot(kva_line, kva_line * pf_val, linestyle=style, linewidth=1.2,
            alpha=0.7, label=f'PF = {pf_val}')

ax.set_xlabel('Apparent Power (KVA)', fontsize=11)
ax.set_ylabel('Active Power (KW)', fontsize=11)
ax.set_title('Power Triangle: KW vs KVA\nColour = Power Factor\nGenerator 4b — UI (2013-2015)',
             fontsize=12, fontweight='bold')
ax.legend(fontsize=8, loc='upper left')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/p3_power_triangle.png', dpi=150, bbox_inches='tight')
plt.show()
print("Plot 2 saved.")

# PLOT 3: THERMAL ANALYSIS — COOL TEMP vs KW
fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(df['KW'], df['COOL TEMP(oC'], alpha=0.3, color='darkorange', s=15)

X = df[['KW']].values
y = df['COOL TEMP(oC'].values
reg = LinearRegression().fit(X, y)
r2  = r2_score(y, reg.predict(X))
x_line = np.linspace(df['KW'].min(), df['KW'].max(), 100).reshape(-1, 1)
ax.plot(x_line, reg.predict(x_line), color='red', linewidth=2,
        label=f'Linear fit\nTemp = {reg.coef_[0]:.4f} x KW + {reg.intercept_:.2f}\nR² = {r2:.3f}')

ax.axhline(y=90, color='purple', linestyle='--', linewidth=1.5, label='Warning threshold (90°C)')
ax.set_xlabel('Active Power Output (kW)', fontsize=11)
ax.set_ylabel('Cooling Water Temperature (°C)', fontsize=11)
ax.set_title('Thermal Performance: Cooling Temperature vs Load\nGenerator 4b — UI Powerhouse',
             fontsize=12, fontweight='bold')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/p3_thermal.png', dpi=150, bbox_inches='tight')
plt.show()
print("Plot 3 saved.")

print("\n=== THERMAL REGRESSION RESULT ===")
print(f"Equation: Temp = {reg.coef_[0]:.5f} x KW + {reg.intercept_:.3f}")
print(f"R-squared: {r2:.4f}")
print(f"For every 100 kW increase in load, cooling temp rises by ~{reg.coef_[0]*100:.2f}°C")

# PLOT 4: MONTHLY AVERAGE LOAD TREND
df['year_month'] = df['date_parsed'].dt.to_period('M')
monthly = df.groupby('year_month').agg(
    avg_kw=('KW', 'mean'),
    max_kw=('KW', 'max'),
    avg_pf=('P.F', 'mean'),
    count=('KW', 'count')
).reset_index()
monthly['month_num'] = range(len(monthly))

fig, ax1 = plt.subplots(figsize=(13, 5))
ax2 = ax1.twinx()

ax1.fill_between(monthly['month_num'], monthly['avg_kw'], alpha=0.2, color='steelblue')
ax1.plot(monthly['month_num'], monthly['avg_kw'], color='steelblue',
         linewidth=2, marker='o', markersize=4, label='Avg KW')
ax1.plot(monthly['month_num'], monthly['max_kw'], color='steelblue',
         linewidth=1, linestyle='--', alpha=0.6, label='Max KW')
ax2.plot(monthly['month_num'], monthly['avg_pf'], color='darkorange',
         linewidth=2, marker='s', markersize=4, label='Avg Power Factor')

ax1.set_xticks(monthly['month_num'])
ax1.set_xticklabels([str(p) for p in monthly['year_month']], rotation=45, ha='right', fontsize=8)
ax1.set_xlabel('Month', fontsize=11)
ax1.set_ylabel('Active Power (kW)', fontsize=11, color='steelblue')
ax2.set_ylabel('Power Factor', fontsize=11, color='darkorange')
ax2.set_ylim(0.8, 1.0)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc='upper left')

ax1.set_title('Monthly Generator Load and Power Factor Trend\nGenerator 4b — UI Powerhouse (2013-2015)',
              fontsize=13, fontweight='bold')
ax1.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/p3_monthly_trend.png', dpi=150, bbox_inches='tight')
plt.show()
print("Plot 4 saved.")

# LOAD FACTOR AND EFFICIENCY ANALYSIS
# Assuming generator rated at 1000 kW (typical for this class)
rated_kw = 1000.0
load_factor_gen = df['KW'].mean() / rated_kw

print("\n=== GENERATOR EFFICIENCY ANALYSIS ===")
print(f"Assumed rated capacity: {rated_kw:.0f} kW")
print(f"Average load: {df['KW'].mean():.1f} kW")
print(f"Generator load factor: {load_factor_gen:.3f} ({load_factor_gen*100:.1f}%)")
print(f"Average power factor: {df['P.F'].mean():.4f}")
reactive_loss_pct = (1 - df['P.F'].mean()) * 100
print(f"Estimated reactive power component: {reactive_loss_pct:.2f}%")
print(f"\nA load factor of {load_factor_gen:.2f} suggests the generator runs at")
print(f"{load_factor_gen*100:.1f}% of rated capacity on average.")
if load_factor_gen < 0.5:
    print("This is below 50% — the generator may be oversized for typical load,")
    print("or significant load shedding occurs at this institution.")
else:
    print("This is a reasonable operating range for institutional backup power.")

print("\nAll plots saved to outputs/ folder.")