# On your home directory @iris, you should have a D3DRDB.sybase_login file with your credentials
# for accessing the d3d databases (https://urldefense.com/v3/__https://nomos.gat.com/DIII-D/comp/database/d3drdb/__;!!DZ3fjg!4DUvvm5Mm8lKUke-28UaVGnjpkQDdVmX2BMDPiVCO3-VKJFjoMhxVA2fifQPCEBW4DegIliqK8rCGQv62dTS6r0$ ). 
# If running scripts on omega, please copy the credentials file to that server.

import pandas as pd
import pyodbc
import os
import urllib.parse
from pathlib import Path
import warnings
try:
    import sqlalchemy as sa
    SQLALCHEMY_FLAG = True
except ImportError:
    SQLALCHEMY_FLAG = False

def get_connection_info():
    """"Parse the text file with database credentials on home directory and 
    returns the database connection settings as a dictionary."""
    username = ''
    password = ''
    files = ['D3DRDB.sybase_login', 'd3drdb.sybase_login']

    def parse_login1(ff):
        return [x.strip() for x in ff.read().split(':')[-2:]]

    def parse_login2(ff):
        return [x.strip() for x in ff.readlines()[-2:]]

    parsers = [parse_login1, parse_login2]
    for login_file in files:
        login_file = str(Path.home() / login_file)
        if os.path.exists(login_file):
            for i, parser in enumerate(parsers):
                try:
                    with open(login_file, 'r') as _f:
                        username, password = parser(_f)
                    break
                except Exception:
                    pass
    connection = {'UID': f'{username}',
                  'PWD': f'{password}',
                  'SERVER': 'd3drdb.gat.com',
                  'PORT': '8001',
                  'DRIVER': 'FreeTDS',
                  'TDS_Version': '8.0'}
    return connection


def db_query(query, db="D3DRDB", **kwargs):
    """Returns a pandas DataFrame with the results of a d3drdb query."""
    connection = get_connection_info()
    connection['DATABASE'] = db
    df = None

    if SQLALCHEMY_FLAG:
        try:
            # Build a full ODBC string, then URL-encode it for SQLAlchemy
            odbc_str = (
                f"DRIVER={{{connection['DRIVER']}}};"
                f"SERVER={connection['SERVER']};"
                f"PORT={connection['PORT']};"
                f"DATABASE={connection['DATABASE']};"
                f"UID={connection['UID']};"
                f"PWD={connection['PWD']};"
                f"TDS_Version={connection['TDS_Version']};"
            )
            conn_str = "mssql+pyodbc:///?odbc_connect=" + urllib.parse.quote_plus(odbc_str)
            engine = sa.create_engine(conn_str, pool_pre_ping=True)
            with engine.connect() as cnxn:
                df = pd.read_sql(query, cnxn, **kwargs)
        except Exception as e:
            # Fallback to raw pyodbc; reuse the same params (add DATABASE)
            cnxn = pyodbc.connect(**connection)
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=UserWarning, message=".*pandas only supports SQLAlchemy connectable.*")
                    df = pd.read_sql(query, cnxn, **kwargs)
            finally:
                cnxn.close() 
    else:
        # Fallback to raw pyodbc; reuse the same params (add DATABASE)
        cnxn = pyodbc.connect(**connection)
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning, message=".*pandas only supports SQLAlchemy connectable.*")
                df = pd.read_sql(query, cnxn, **kwargs)
        finally:
            cnxn.close()

    return df

if __name__ == "__main__":
    # full list of tables and columns available at https://urldefense.com/v3/__https://nomos.gat.com/DIII-D/comp/database/d3drdb/columnlist_process.php?database=D3DRDB&table=SUMMARIES__;!!DZ3fjg!4DUvvm5Mm8lKUke-28UaVGnjpkQDdVmX2BMDPiVCO3-VKJFjoMhxVA2fifQPCEBW4DegIliqK8rCGQv6kQkdd_8$ 

# dr3rb
#['shot', 'time_of_shot', 'pulse_length', 'topology', 'a', 'r', 'rsurf', 'delta_u', 'delta_l', 'kappa', 'zmaxis', 't_efit', 'betanmax', 't_betanmax', 'poh', 'prad', 'pbeam', 't_pbeam', 'pech', 't_pech', 'btormax', 'btor', 'btorsign', 'wtotmax', 't_wtotmax', 'nemax_co2', 't_nemax_co2', 'nemax_thomson', 'temax_ece', 'temax_thomson', 'ffault', 't_ffault', 'pfw', 't_fw', 't_disrupt', 'portdsp', 'ipmax', 't_ipmax', 'ip', 'ipsign', 'lock_time', 'bm_eng', 'ech_eng', 'low_dv_out_baf_cryo', 'upp_dv_out_baf_cryo', 'upp_dv_pf_baf_cryo', 't_78', 't_forced_disrupt', 'gas', 'gas_amount', 'gas_imp', 'gas_imp_amount', 'gamma_n', 't_gamma_n', 'neutrons', 'lpi', 'dpi', 'daysvent', 'shotsvent', 'zeff', 'glow_time', 'patch_panel', 'updated', 'fbs', 'ip_flat', 't_ip_flat', 'ip_flat_duration', 'ip_flat_sdev', 'ready_time', 'FE23_AVG', 'FE16_AVG', 'NI26_AVG', 'NI17_AVG', 'MO32_AVG', 'FE23_MAX', 'FE16_MAX', 'NI26_MAX', 'NI17_MAX', 'MO32_MAX', 'DENSITY_AVG', 'plhmax', 't_plhmax']

#plasmas
# ['idx', 'experiment', 'shot', 'shot_comment', 'code_name', 'run_type', 'run_id', 'tree', 'full_pathname', 'run_comment', 'date_run', 'run_by', 'deleted', 'goodness', 'start_time', 'stop_time', 'runtag', 'efit', 'mdsserver']

    query = (
        "SELECT * "
        "FROM plasmas  "
        "where shot>=2060058 "
    )
    # Only get column names, not content
    df_cake = db_query(query, db="code_rundb")
    print(df_cake.columns.tolist())
    df_cake = db_query(query, db="code_rundb")

    query = (
        "SELECT shot, tree, run_id, experiment, run_by, run_type, run_comment, goodness, deleted, idx "
        "FROM plasmas "
        "where code_name LIKE 'EFIT' AND deleted = 0 and goodness = 1 AND experiment like 'D3D' AND run_comment LIKE '%FDP%' "
        "ORDER BY shot DESC"
    )
    df_cake = db_query(query, db="code_rundb")

    query = (
        "select shot, PULSE_LENGTH, IP_FLAT_DURATION, time_of_shot, IP, BTOR, PBEAM, PECH, TOPOLOGY "
        "from summaries "
        "where shot>=149058 and pulse_length > 4 and TOPOLOGY like 'SNB' "
    )
    df_shots = db_query(query)

    df_joined = pd.merge(df_shots, df_cake, left_on='shot', right_on='shot', how='inner')
    print(df_joined)
    df_joined.to_excel("d3d_cake_fdp_4s_duration_SNB.xlsx", index=False)



    #df = db_query("select shot, time_of_shot from summaries where shot>=200000 and shot<=200100")
    #df['time_of_shot'] = df['time_of_shot'].dt.strftime('%Y-%m-%d')

    #df_shots = db_query("select shot, time_of_shot, PULSE_LENGTH, IP_FLAT_DURATION, IP, IP_FLAT, ip_flat_sdev, BTOR, PBEAM, PECH, TOPOLOGY, PATCH_PANEL, A, R, KAPPA, DELTA_U, DELTA_L,  WTOTMAX, NEMAX_THOMSON, TEMAX_THOMSON, T_EFIT \
    #                        from summaries \
    #                        where shot>=175383 and \
    #                              ip_flat_duration>2000")

    # query = (
    #     "SELECT shot, tree, run_id, experiment, run_by, run_type, run_comment, goodness, deleted, idx "
    #     "FROM plasmas "
    #     "where code_name LIKE 'EFIT' AND deleted = 0 and goodness = 1 AND experiment like 'D3D' AND run_comment LIKE '%FDP%' "
    #     "ORDER BY shot DESC"
    # )
    # df = db_query(query, db="code_rundb")
    # df_filtered = df.loc[df.groupby('shot')['idx'].idxmax()].reset_index()
    # df_filtered.to_csv('d3d_cake_fdp_runs.csv', index=False)


    # query = (
    #     "SELECT shot, tree, run_id, experiment, run_by, run_type, run_comment, goodness, deleted, idx "
    #     "FROM plasmas "
    #     "where code_name LIKE 'EFIT' AND deleted = 0 and goodness = 1 AND experiment like 'D3D' AND run_comment LIKE '%CAKE%' AND run_comment LIKE '%with MSE%' "
    #     "ORDER BY shot DESC"
    # )
    # df = db_query(query, db="code_rundb")
    # df_filtered = df.loc[df.groupby('shot')['idx'].idxmax()].reset_index()
    # df_filtered.to_csv('d3d_cake_with_mse_runs.csv', index=False)

    # db_query(query, db="code_rundb")
    # query = (
    #     "SELECT shot, tree, run_id, experiment, run_by, run_type, run_comment, goodness, deleted, p.idx "
    #     "FROM plasmas p "
    #     "where code_name LIKE 'EFIT' AND deleted = 0 and goodness = 1 AND experiment like 'D3D' and shot =206068 "
    #     "ORDER BY shot DESC"
    # )