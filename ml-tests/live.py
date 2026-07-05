import pandas as pd
import numpy as np
import sys
import joblib
import openpyxl
from jinja2 import Template
from datetime import datetime

custom_scaler_path=r"..\CustomLibs\hcustom_helper"
symbols_path="..\\ML Tests\\results_27102025-2.xlsx"
#sys.path.append(utils_path)

import importlib
import hcustom_data.ibkr_historical_data as ibkr_historical_data
import hcustom_ml.data_wrangling as data_wrangling
import hcustom_ml.ml_helper as ml_helper
import hcustom_helper.email_helper as email_helper

import sys
sys.path.append(custom_scaler_path)

#from hcustom_helper.custom_scaler import CustomTimeSeriesScaler as custom_scaler

#,hcustom_ml.data_wrangling,hcustom_ml.ml_helper,hcustom_helper.email_helper

#from hcustom_helper.custom_scaler import CustomTimeSeriesScaler

ibkr_historical_data.start_connection(clientId=3,port=4001)

variable_columns= [
        {
            "used_variables": ["BarCount", "Volume", "POC", "Return"],
            "with_log": [
                "Volume", "BarCount", "POC", "Return",
                *[f"BarCount_lag_{i}" for i in range(1, 11)],
                *[f"Volume_lag_{i}" for i in range(1, 11)],
                *[f"POC_lag_{i}" for i in range(1, 11)],
                *[f"Return_lag_{i}" for i in range(1, 11)],
            ]
        },
        {
            "used_variables": ["BarCount", "Volume", "POC", "Return","Volatility"],
            "with_log": [
                "Volume", "BarCount", "POC", "Return","Volatility",
                *[f"BarCount_lag_{i}" for i in range(1, 11)],
                *[f"Volume_lag_{i}" for i in range(1, 11)],
                *[f"POC_lag_{i}" for i in range(1, 11)],
                *[f"Return_lag_{i}" for i in range(1, 11)],
                *[f"Volatility_lag_{i}" for i in range(1, 11)],
            ]
        }
    ]

all_results=pd.read_excel(symbols_path, sheet_name="Results")

# Remove unnecessary items based on the work that we made in excel(Result.xlsx)
all_results=all_results[~all_results['Symbol'].isin(['AGQ', 'BND','DBA','DBB','GLD','SLV','VPL','XLF'])]

# Example grouping and averaging
result = (
    all_results.groupby(['Symbol', 'model', 'scaler','variables', 'threshold', 'horizon'])['Diff 2']
      .mean()
      .reset_index()
)
max_per_symbol = result.loc[result.groupby('Symbol')['Diff 2'].idxmax()].reset_index(drop=True)

print(max_per_symbol)
results=[]


email_sections = []  # collect symbol-by-symbol notification blocks
debug_sections = []  # collect last 5 rows of each merged_df

for index, row in max_per_symbol.iterrows():
    symbol=row["Symbol"]
     # Find the matching dictionary
    used_vars=row["variables"].split(',')
    match = next(
        (v for v in variable_columns if set(v["used_variables"]) == set(used_vars)),
        None
    )
    variables=match["with_log"]
    threshold=row["threshold"]
    horizon=row["horizon"]
    print(f"================================{symbol}- {threshold} - {horizon} days ================================")
    
    #preprocess
    data=ibkr_historical_data.get_historical_data(symbol,bar_size="5 mins", duration="3 M", batch_size=1)
    data=data_wrangling.add_time_bucket(data)
    bigger_time_frame_data=data_wrangling.pre_process_live(data)
    bigger_time_frame_data,lag_cols=data_wrangling.lag_data(bigger_time_frame_data,cols=['BarCount','Volume','POC','Return','Volatility'],lags=[1,2,3,4,5,6,7,8,9,10])
    #ml
    X = bigger_time_frame_data[variables]
    loaded_model = joblib.load(f"LiveModels/{symbol}_logreg_model.pkl")
    
    scaler=row["scaler"]
    combine_index=X.index
    if scaler=="Custom":
        print("Custom Scaler Applied")
        # Identify feature groups
        scaler_none_columns = [s for s in variables if any(sub in s for sub in ['CMF', 'Return'])]
        scaler_log_zscore = [s for s in variables if any(sub in s for sub in ['Volume', 'BarCount','Volatility'])]
        scaler_log = [s for s in variables if 'POC' in s]

        # Define configuration
        config = {
            'log_zscore': scaler_log_zscore,
            'zscore': [],
            'log': scaler_log,
            'none': scaler_none_columns
        }

        # Apply your custom time-series scaler
        scaler_loaded = joblib.load(f"LiveModels/{symbol}_custom_scaler.pkl")
        #scaler = CustomTimeSeriesScaler(window=20)
        X_scaled = scaler_loaded.fit_transform(X, config)
        combine_index=X_scaled.index
    else:
        scaler_loaded = joblib.load(f"LiveModels/{symbol}_scaler.pkl")
        X_scaled = scaler_loaded.transform(X)
        
    
    #print(X_scaled)
    y_pred = loaded_model.predict(X_scaled)
    y_proba = loaded_model.predict_proba(X_scaled)
    proba_df = pd.DataFrame(y_proba, columns=loaded_model.classes_, index=combine_index)
    cols_to_keep = ['Close','Return', 'ReturnEncoded']
    subset_original = bigger_time_frame_data.loc[proba_df.index, cols_to_keep]

    # Join with all columns from proba_df
    merged_df = subset_original.join(proba_df)
    merged_df=merged_df.rename(columns={1: "Signal",0:"No Signal"}).round(3)
    merged_df.index=merged_df.index.date
    
    #Extract values needed for email
    # -------------------------------
    last_row = merged_df.iloc[-1]
    last_signal = last_row["Signal"]

    last3_html = merged_df.tail(3).to_html(classes="table", border=1)
    last5_html = merged_df.tail(5).to_html(classes="table", border=1)

    # Save as debug block for end-of-email
    debug_sections.append(f"""
        <h3>{symbol} — Son 5 Kayıt</h3>
        {last5_html}
        <br>
    """)

    # ---------------------------------------
    # Only send alert if condition is triggered
    # ---------------------------------------
    if last_signal > threshold:
        email_sections.append(f"""
            <li>
                <b>{symbol} — Signal Triggered</b><br>
                Signal: {last_signal} (Threshold: {threshold}, Horizon: {horizon})<br>
                Son 3 kayıt:<br>
                {last3_html}
                <br><br>
            </li>
        """)


    print(merged_df.tail(5))

# ------------------------
# Build the final HTML body
# ------------------------

template = Template("""
<html>
<head>
    <style>
        body {
            font-family: Arial, sans-serif;
            font-size: 14px;
        }
        .table {
            border-collapse: collapse;
            margin-top: 5px;
        }
        .table th, .table td {
            border: 1px solid #555;
            padding: 4px 6px;
        }
        .table th {
            background-color: #eee;
        }
    </style>
</head>
<body>

<h2>📡 Trading Signals Notification</h2>

{% if email_sections %}
    <h3>🔥 Triggered Alerts</h3>
    <ul>
        {{ email_sections|safe }}
    </ul>
{% else %}
    <p>No symbols triggered today.</p>
{% endif %}

<hr>
<h2>📊 Son 5 Kayıt (Tüm Semboller)</h2>
{{ debug_sections|safe }}

</body>
</html>
""")

html_email_body = template.render(
    email_sections="".join(email_sections),
    #debug_sections="".join(debug_sections)
    debug_sections=""
)

print("\n===== HTML EMAIL BODY GENERATED =====")
print(html_email_body)
today_str = datetime.today().strftime("%Y-%m-%d")
subject = f"{today_str} Signals"
email_helper.send_gmail("your-email@example.com",subject,html_email_body)