# Energy Systems Analysis - University of Ibadan Powerhouse & Residential Audit

**Author:** Ajayi Oreoluwa Ruth  
**Institution:** University of Ibadan, Nigeria  
**Period of Data Collection:** April 2013 – February 2015 (Generator); December 2024 (Grid Supply); 2023 (Residential Audit)  
**Tools:** Python, pandas, NumPy, matplotlib, seaborn, scikit-learn

---

## Overview

This repository contains three data analysis projects drawn from real energy engineering fieldwork conducted at the University of Ibadan Powerhouse and a residential property in Ibadan, Nigeria. The work was carried out during my undergraduate studies and NYSC service year as part of energy auditing and powerhouse monitoring activities.

The projects apply mathematical and statistical methods - including linear regression, load factor analysis, power factor geometry, and time-series analysis, to real-world electrical engineering data.

---

## Repository Structure

```
ui_energy_analysis/
    data/
        Enery_Audit_for_a_home.xlsx       # Residential energy audit data
        GENERATOR_4b.xlsx                  # Generator 4b operational logs
        POWER_HOUSE_11KV.xlsx             # UI Powerhouse 11KV grid supply data
    outputs/                               # Generated plots (created on run)
    project1_home_audit.py                # Project 1 - Residential audit analysis
    project2_powerhouse_11kv.py           # Project 2 - Grid supply analysis
    project3_generator_4b.py              # Project 3 - Generator characterisation
    README.md
```

---

## Project 1 - Residential Energy Audit: Load Profile Analysis

**File:** `project1_home_audit.py`  
**Dataset:** `Enery_Audit_for_a_home.xlsx`

### What this project does
Analyses the energy consumption of a residential property in Ibadan across 26 appliances and 7 locations. The audit data includes connected load (kW), hours of use, peak load, base load, and a full 30-minute load distribution profile across 24 hours.

### Mathematical concepts applied
- **Load Factor** = Average Load / Peak Load - measures how efficiently load is spread across the day
- **Demand Factor** = Peak Load / Connected Load - measures what fraction of installed capacity is used simultaneously
- **Diversity Factor** = Connected Load / Peak Load - inverse of demand factor, used in network sizing
- **Linear Regression** - models the relationship between hours of use and daily energy consumption (kWh)

### Key findings
- Total connected load: 12.11 kW across 26 appliances
- Total daily energy consumption: 43.65 kWh
- Load factor of approximately 0.76 indicating significant peak-off-peak variation typical of residential properties
- The inverter is the single largest energy consumer, accounting for approximately 22% of total daily energy
- Linear regression confirms hours of use as a significant predictor of daily energy consumption

### Outputs
- `p1_load_profile.png` - 24-hour half-hourly load curve
- `p1_energy_by_location.png` - energy consumption by room
- `p1_top_appliances.png` - top 10 appliances by daily energy use
- `p1_regression.png` - linear regression: hours of use vs energy consumption

---

## Project 2 - Grid Supply Reliability and Power Quality Analysis

**File:** `project2_powerhouse_11kv.py`  
**Dataset:** `POWER_HOUSE_11KV.xlsx`

### What this project does
Analyses 18 days of half-hourly grid supply readings from two 11KV PHCN incomers at the University of Ibadan Powerhouse in December 2024. This data was personally collected during powerhouse monitoring activities. Each incomer supplies voltage (kV), current (A), power factor, and active power (MW).

### Mathematical concepts applied
- **Active Power** P = V x I x PF - relationship between voltage, current, power factor and real power
- **Voltage regulation** - deviation from nominal 11 kV assessed against a ±5% tolerance band
- **Power factor analysis** - distribution and frequency of low power factor readings (PF < 0.90)
- **Pearson correlation and linear regression** - load sharing relationship between the two incomers

### Key findings
- 249 valid half-hourly readings across 18 days
- Both incomers maintain voltage close to 11 kV nominal with occasional dips
- Power factor on both incomers averages above 0.93, indicating good reactive power management
- Strong positive correlation between Incomer 1 and Incomer 2 power delivery suggests coordinated load sharing
- Percentage of readings within acceptable ±5% voltage band reported per incomer

### Outputs
- `p2_daily_power.png` - daily average and peak MW delivered across December 2024
- `p2_power_factor.png` - power factor distribution histograms for both incomers
- `p2_voltage_stability.png` - voltage readings plotted against nominal and tolerance limits
- `p2_incomer_correlation.png` - scatter plot and regression of load sharing between incomers

---

## Project 3 - Generator Load Characterisation and Thermal Performance Analysis

**File:** `project3_generator_4b.py`  
**Dataset:** `GENERATOR_4b.xlsx`

### What this project does
Analyses 1,142 hourly operational log entries for Generator 4b at the University of Ibadan Powerhouse, spanning April 2013 to February 2015. Variables include active power (kW), apparent power (kVA), power factor, cooling water temperature, oil pressure, and cumulative running hours.

### Mathematical concepts applied
- **Power triangle geometry** - KW = KVA x cos(theta), where cos(theta) is the power factor, visualised as a scatter plot with PF reference lines
- **Data validation** - computed PF from KW/KVA compared to recorded PF to verify data integrity
- **Linear regression** - models cooling temperature as a function of active power output (thermal characterisation)
- **Generator load factor** = Average KW / Rated KW - assesses how efficiently the generator is utilised
- **Time-series trend analysis** - monthly average load and power factor tracked across 22 months

### Key findings
- Clean dataset: 912 valid readings after outlier removal
- Mean active power output approximately 550 kW with standard deviation of 290 kW, indicating high variability
- Cooling temperature increases linearly with load - regression equation and R² reported in output
- Power factor consistently above 0.90 across most operating periods
- Monthly trend analysis reveals load patterns and periods of low generator utilisation

### Outputs
- `p3_kw_distribution.png` - histogram of active power output
- `p3_power_triangle.png` - KW vs KVA scatter with power factor reference lines
- `p3_thermal.png` - cooling temperature vs active power with regression line
- `p3_monthly_trend.png` - monthly average load and power factor across 22 months

---

## How to Run

**Install requirements:**
```bash
python -m pip install pandas openpyxl numpy matplotlib seaborn scikit-learn
```

**Run each project:**
```bash
python project1_home_audit.py
python project2_powerhouse_11kv.py
python project3_generator_4b.py
```

All plots are saved automatically to the `outputs/` folder.

---

## Data Sources and Ethical Note

All data was collected personally during NYSC service at the University of Ibadan. No data has been fabricated or generated artificially. The residential audit dataset is anonymised. Generator and powerhouse data relates to institutional infrastructure at the University of Ibadan, Nigeria.

---

## Relevance

These projects represent the intersection of my engineering background and my developing data science skillset. The mathematical foundations here - regression, statistical analysis, time-series patterns, and load factor optimisation, directly connect to the machine learning and Bayesian inference methods. My goal is to apply AI and ML techniques to African energy systems problems: grid reliability prediction, demand forecasting, and anomaly detection in institutional power infrastructure.