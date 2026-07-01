import pandas as pd
import pandas_datareader.data as web

def get_ff_factors(start:str,end:str,model:str="5factor") -> pd.DataFrame:
    ff5=web.DataReader("F-F_Research_Data_5_Factors_2x3_daily","famafrench",start=start,end=end)[0]/100.0

    if model == "1factor":
        return ff5[["Mkt-RF","RF"]]
    if model == "3factor":
        return ff5[["Mkt-RF","SMB","HML","RF"]]
    if model == "5factor":
        return ff5
    #adding momentum and reversal(to get to 8 factors)
    mom = web.DataReader("F-F_Momentum_Factor_daily","famafrench",start=start,end=end)[0]/100.0
    str_rev=web.DataReader("F-F_ST_Reversal_Factor_daily","famafrench",start=start,end=end)[0]/100.0
    lt_rev =web.DataReader("F-F_LT_Reversal_Factor_daily","famafrench",start=start,end=end)[0]/100.0
    out =ff5.join(mom,how="inner").join(str_rev,how="inner").join(lt_rev,how="inner")
    return out

def get_risk_free_rate(start:str,end:str) -> pd.Series:
    return get_ff_factors(start,end,model="1factor")["RF"]


if __name__ == "__main__":
    df=get_ff_factors("2020-01-01","2020-12-31",model="8factor")
    print(df.head())
    print(f"\n{len(df)} daily observations, columns:{list(df.columns)}")