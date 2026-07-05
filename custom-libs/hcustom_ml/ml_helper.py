"""Train a logistic-regression trade-signal model and backtest its returns.

``apply_ml`` fits the classifier on a chronological train/test split and hands
the test-set signal probabilities to ``get_cumulative``, which compounds returns
only while a signal is active.
"""

from sklearn.preprocessing import PowerTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import numpy as np
import pandas as pd

def class_accuracy(y_true, y_pred, class_label):
    """Accuracy restricted to the rows whose true label is ``class_label``.

    Useful for judging how well the model catches the positive (signal) class,
    which is what matters for trading decisions.
    """
    mask = (y_true == class_label)
    return np.mean(y_true[mask] == y_pred[mask])
def get_cumulative(df, horizon=3, threshold=0.65, return_col="Return", prob_col="Signal"):
    """
    Calculate cumulative return based on condition:
    - If prob_col > threshold: compound current return.
    - If prob_col <= threshold: compound next `horizon` rows' return additionally.
    - Always carry forward cumulative result (never reset).

    Parameters:
        df (pd.DataFrame): Input dataframe.
        horizon (int): Number of rows to look ahead when prob_col <= threshold.
        threshold (float): Cutoff value for prob_col.
        return_col (str): Column name with returns.
        prob_col (str): Column name with probability/score.

    Returns:
        pd.Series: cumulative returns as a new column.
    """
    cumulative = 1.0
    result = []
    money_allocated=[]
    signal=0          # 1 while a position is held, 0 while flat
    signal_index=-1   # bar index at which the current signal fired
    for i in range(len(df)):
            #continue
        allocated=0

        # While a signal is active, keep compounding returns until the holding
        # horizon elapses, then go flat.
        if signal==1:
            if (signal_index+horizon)>=i:
                cumulative*=(1+df.iloc[i][return_col])
                allocated=1
            else:
                signal=0
                signal_index=-1

        # A probability above the threshold (re)arms the signal at this bar.
        if df.iloc[i][prob_col] > threshold:
            signal=1
            signal_index=i

        result.append(cumulative)
        money_allocated.append(allocated)

    df["CumulativeReturn"] = result
    df["Allocated"]=money_allocated
    return df

def apply_ml(bigger_time_frame_data, variable_columns,_scaler="Standard",target_column='T+1 ReturnEncoded',threshold=0.65,horizon=3):
    """Fit a logistic-regression signal model and backtest it.

    Args:
        bigger_time_frame_data (pd.DataFrame): Feature frame from ``data_wrangling``.
        variable_columns (list): Feature column names to train on.
        _scaler (str): ``"Standard"`` (StandardScaler) or ``"Power"`` (Yeo-Johnson).
        target_column (str): Label column (default next-period encoded return).
        threshold (float): Signal probability cutoff for the backtest.
        horizon (int): Holding horizon in bars for the backtest.

    Returns:
        tuple: ``(result_df, class1_accuracy, fitted_model, fitted_scaler)``.
    """
    X = bigger_time_frame_data[variable_columns]
    y = bigger_time_frame_data[target_column]

    #Splitting
    # Chronological 80/20 split (no shuffling) to avoid look-ahead leakage.
    split_idx = int(len(bigger_time_frame_data) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    #Normalization
    # Scale features
    scaler=StandardScaler()
    if _scaler=="Power":
        scaler=PowerTransformer(method='yeo-johnson')
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # Model
    # Balanced class weights compensate for the rarity of the positive signal.
    model = LogisticRegression(class_weight='balanced',solver='lbfgs',max_iter=1000)

    model.fit(X_train_scaled, y_train)

    # Step 6: Predict and evaluate
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)


    #Class 1 accuracy
    acc_class1 = class_accuracy(y_test, y_pred, class_label=1)

    #Merge prediction and real
    proba_df = pd.DataFrame(y_proba, columns=model.classes_, index=X_test.index)
    cols_to_keep = ['Return', 'ReturnEncoded', 'T+1 ReturnEncoded']
    subset_original = bigger_time_frame_data.loc[proba_df.index, cols_to_keep]

    # Join with all columns from proba_df
    merged_df = subset_original.join(proba_df)
    merged_df=merged_df.rename(columns={1: "Signal",0:"No Signal"})
    result=get_cumulative(merged_df,horizon=horizon,threshold=threshold)

    #trade_day=len(result)
    #allocated_day=len(result[result['Allocated']==1])
    #print(f'Total Trade Day= {str(trade_day)}')
    #print(f'Allocated Day  = {str(allocated_day)}')
    #print(f'Allocation %   = {str(allocated_day/trade_day)}')

    return result,acc_class1,model,scaler
