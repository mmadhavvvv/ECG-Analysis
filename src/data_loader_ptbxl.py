import pandas as pd
import numpy as np
import wfdb
import ast
import os

def load_ptbxl_data(data_dir, sampling_rate=500):
    """
    Loads PTB-XL dataset.
    
    Args:
        data_dir (str): Path to PTB-XL data (containing ptbxl_database.csv)
        sampling_rate (int): 100 or 500. Default 500.
        
    Returns:
        X (np.array): (N_samples, 5000, 12) if 500Hz
        y (np.array): (N_samples,) - Integer encoded superclass
        classes (list): List of class names
    """
    
    print(f"Loading PTB-XL data from {data_dir}...")
    
    # 1. Load database index
    df = pd.read_csv(os.path.join(data_dir, 'ptbxl_database.csv'), index_col='ecg_id')
    df.scp_codes = df.scp_codes.apply(lambda x: ast.literal_eval(str(x)))
    
    # 2. Load SCP Statements for label mapping
    scp_df = pd.read_csv(os.path.join(data_dir, 'scp_statements.csv'), index_col=0)
    scp_df = scp_df[scp_df.diagnostic == 1]
    
    # Create mapping: specific_diagnostic -> superclass
    diag_agg_df = scp_df.groupby('diagnostic_class')['diagnostic_class'].count() # just to see classes
    # 'diagnostic_class' column contains: NORM, MI, STTC, CD, HYP
    
    def aggregate_diagnostic(y_dic):
        tmp = []
        for key in y_dic.keys():
            if key in scp_df.index:
                tmp.append(scp_df.loc[key].diagnostic_class)
        # Prioritize most critical: MI > CD > HYP > STTC > NORM
        # This is a simplification for single-label classification
        if 'MI' in tmp: return 'MI'
        if 'CD' in tmp: return 'CD'
        if 'HYP' in tmp: return 'HYP'
        if 'STTC' in tmp: return 'STTC'
        if 'NORM' in tmp: return 'NORM'
        return 'Unknown'

    df['diagnostic_superclass'] = df.scp_codes.apply(aggregate_diagnostic)
    
    # Filter out Unknowns
    df = df[df.diagnostic_superclass != 'Unknown']
    
    # Split train/test (stratified by fold recommended by authors)
    # Folds 1-8: Train, 9: Val, 10: Test
    # For this script we will return all data found on disk and let split happen later, 
    # BUT since we might only have downloaded a subset, we need to check which files exist.
    
    X = []
    y = []
    
    # Check which files actually exist (since we might have partial download)
    print("Loading signals (this depends on downloaded files)...")
    
    count = 0
    valid_indices = []
    
    for idx, row in df.iterrows():
        # filename_hr for 500Hz, filename_lr for 100Hz
        col_name = 'filename_hr' if sampling_rate == 500 else 'filename_lr'
        fname = row[col_name]
        
        # full path
        # fname in csv is like 'records500/00000/00001_hr'
        # we need to join with data_dir
        # But 'records500' is a folder inside data_dir
        
        header_path = os.path.join(data_dir, fname + '.hea')
        
        if os.path.exists(header_path):
            try:
                # Load signal
                record_path = os.path.join(data_dir, fname)
                signal, meta = wfdb.rdsamp(record_path)
                
                # Check shape (should be 5000, 12 for 500Hz)
                if signal.shape == (5000, 12):
                    X.append(signal)
                    y.append(row['diagnostic_superclass'])
                    valid_indices.append(idx)
                    count += 1
            except Exception as e:
                print(f"Failed to load {fname}: {e}")
        
        # Limit for dev if needed, or if count matches our download limit
        if count >= 1000: # Safety cap for memory if user downloaded everything? 1000 * 5000 * 12 floats is ~240MB. OK.
            # actually 1000 samples is small enough.
            pass

    if count == 0:
        print("WARNING: No matching signal files found locally. Did the download script finish?")
        return np.array([]), np.array([]), []

    X = np.array(X)
    y = np.array(y)
    
    # Encode labels
    # 0: NORM, 1: STTC, 2: CD, 3: HYP, 4: MI (Critical)
    # Let's verify classes
    # We want a consistent mapping
    label_map = {'NORM': 0, 'STTC': 1, 'CD': 2, 'HYP': 3, 'MI': 4}
    # Inverse map for display
    # classes = ['NORM', 'STTC', 'CD', 'HYP', 'MI']
    
    y_int = np.array([label_map[l] for l in y])
    
    print(f"Loaded {len(X)} samples. Shape: {X.shape}")
    return X, y_int, label_map

if __name__ == "__main__":
    # Test
    # Assuming run from project root
    X, y, _ = load_ptbxl_data('data/ptbxl')
    print(np.unique(y, return_counts=True))
