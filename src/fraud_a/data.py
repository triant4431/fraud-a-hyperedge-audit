"""Memory-conscious loader for the labeled IEEE training tables only."""
from pathlib import Path
import pandas as pd


def load_ieee(data_dir, max_rows=None, file_end=None):
    """Return (time-sorted frame, file_end); prefix end defaults to subset end."""
    root = Path(data_dir)
    if root.name in ('test_transaction.csv', 'test_identity.csv') or root.is_file():
        raise ValueError('expected a directory containing labeled train files, never test files')
    if max_rows is not None and (not isinstance(max_rows, int) or max_rows <= 0):
        raise ValueError('max_rows must be a positive integer')
    cols = ['TransactionID', 'TransactionDT', 'TransactionAmt', 'isFraud', 'card1', 'addr1', 'P_emaildomain', 'R_emaildomain']
    dtype = {'TransactionID': 'int32', 'TransactionDT': 'int32', 'TransactionAmt': 'float32', 'isFraud': 'int8', 'card1': 'float32', 'addr1': 'float32', 'P_emaildomain': 'category', 'R_emaildomain': 'category'}
    # Chunk selection preserves the true global time prefix even if the file is unordered.
    chunks = pd.read_csv(root / 'train_transaction.csv', usecols=cols, dtype=dtype, chunksize=100000)
    selected = None
    for chunk in chunks:
        selected = chunk if selected is None else pd.concat([selected, chunk], ignore_index=True)
        if max_rows is not None:
            selected = selected.nsmallest(max_rows, ['TransactionDT', 'TransactionID'])
    for col in ('P_emaildomain', 'R_emaildomain'):
        selected[col] = selected[col].astype('category')
    selected = selected.sort_values(['TransactionDT', 'TransactionID'], kind='stable')
    identity = pd.read_csv(root / 'train_identity.csv', usecols=['TransactionID', 'DeviceInfo'], dtype={'TransactionID': 'int32', 'DeviceInfo': 'category'})
    selected = selected.merge(identity, on='TransactionID', how='left', validate='one_to_one', sort=False).reset_index(drop=True)
    if selected.empty:
        raise ValueError('labeled transaction file is empty')
    return selected, float(selected.TransactionDT.max() if file_end is None else file_end)
