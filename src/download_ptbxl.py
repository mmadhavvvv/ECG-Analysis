import wfdb
import os
import pandas as pd

def download_ptbxl():
    data_dir = "data/ptbxl"
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        
    print(f"Downloading PTB-XL metadata to {data_dir}...")
    
    # 1. Download Metadata files using dl_files
    # Note: wfdb.dl_files takes a list of file names relative to the DB root
    try:
        wfdb.dl_files('ptb-xl', data_dir, ['ptbxl_database.csv', 'scp_statements.csv'])
        print("Metadata downloaded successfully.")
    except Exception as e:
        print(f"Error downloading metadata: {e}")
        return

    # 2. Read database to find records
    try:
        df = pd.read_csv(os.path.join(data_dir, 'ptbxl_database.csv'), index_col='ecg_id')
    except Exception as e:
        print(f"Could not read database CSV: {e}")
        return

    print("Downloading a sample subset of records (first 100)...")
    
    # Get first 100 records (filenames)
    # The filenames in the CSV (e.g. 'records500/00000/00001_hr') exclude extensions
    records_to_dl_files = []
    
    # Let's download first 50 records to save time/bandwidth
    # Each record has .dat and .hea
    count = 0
    for idx, row in df.iterrows():
        fname = row['filename_hr'] # Use High Res (500Hz)
        records_to_dl_files.append(fname + '.dat')
        records_to_dl_files.append(fname + '.hea')
        count += 1
        if count >= 50:
            break
            
    # wfdb.dl_files expects the list of files
    print(f"Downloading {len(records_to_dl_files)} files...")
    wfdb.dl_files('ptb-xl', data_dir, records_to_dl_files)
    
    print("Download complete.")

if __name__ == "__main__":
    download_ptbxl()
