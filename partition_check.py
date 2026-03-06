from pathlib import Path
import pandas as pd
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import sosfiltfilt, butter

csv = Path('lab_data/comparison_test/Harp-Motion2025-04-07T08_22_29.csv')

df = pd.read_csv(csv, header=None, names=range(13))
df.columns = df.iloc[0]
df = df.drop(0)
print('raw rows', len(df))

col = df['RegisterAddress']
count_int_34 = (col == 34).sum()
count_str_34 = (col == '34').sum()
print('count int 34', count_int_34)
print('count str \"34\"', count_str_34)
print('bins lost if str \"34\" dropped', count_str_34 // 60)

# filterCSV behavior with numeric coercion
reg_addr = pd.to_numeric(df['RegisterAddress'], errors='coerce')
filtered = df[reg_addr.isin([34, 35, 37])].copy()
print('filtered rows', len(filtered))

# packToDf -> keep reg34 only, rename columns
reg34 = filtered[reg_addr == 34].copy()
reg34.columns = [
    'Command','RegisterAddress','Timestamp','Acc_X','Acc_Y','Acc_Z',
    'Gyro_X','Gyro_Y','Gyro_Z','Mag_X','Mag_Y','Mag_Z','MotionCounter'
]
print('reg34 rows', len(reg34))

# timestampConversion -> dropna, normalize
reg34 = reg34.dropna()
print('reg34 rows after dropna', len(reg34))
reg34['Timestamp'] = pd.to_numeric(reg34['Timestamp'], errors='coerce')
reg34 = reg34.dropna(subset=['Timestamp'])
min_t = reg34['Timestamp'].min()
reg34['Timestamp'] = reg34['Timestamp'] - min_t
print('reg34 rows after timestamp normalize', len(reg34))

# getFeatureVector
sos = butter(N=4, Wn=0.5, btype='high', output='sos')
BAap = sosfiltfilt(sos, median_filter(reg34['Acc_Z'].to_numpy(dtype=float), size=3))
BAdv = sosfiltfilt(sos, median_filter(reg34['Acc_X'].to_numpy(dtype=float), size=3))
BAml = sosfiltfilt(sos, median_filter(reg34['Acc_Y'].to_numpy(dtype=float), size=3))
GAap = median_filter(reg34['Acc_Z'].to_numpy(dtype=float), size=3) - BAap
ACCdv = reg34['Acc_X'].to_numpy(dtype=float)
GYRdv = reg34['Gyro_X'].to_numpy(dtype=float)
TotBA = np.sqrt(BAap**2 + BAdv**2 + BAml**2)
feature = pd.DataFrame({'t': reg34['Timestamp'], 'GAap': GAap, 'ACCdv': ACCdv, 'GYRdv': GYRdv, 'TotBA': TotBA})
print('feature rows', len(feature))

# partitionFullDf
bin_size = 60
parts = [feature.iloc[i:i+bin_size] for i in range(0, len(feature), bin_size)]
if parts:
    parts.pop()
print('partitions', len(parts))

# duration-based check
print('t min/max', feature['t'].min(), feature['t'].max())
print('duration', feature['t'].max() - feature['t'].min())
print('expected bins @0.3s', (feature['t'].max() - feature['t'].min()) / 0.3)

print('\\n--- as-is pipeline (no numeric coercion) ---')
filtered_raw = df[df['RegisterAddress'].isin([34, 35, 37])].copy()
print('filtered rows (raw)', len(filtered_raw))
reg34_raw = filtered_raw[filtered_raw['RegisterAddress'] == 34].copy()
reg34_raw.columns = [
    'Command','RegisterAddress','Timestamp','Acc_X','Acc_Y','Acc_Z',
    'Gyro_X','Gyro_Y','Gyro_Z','Mag_X','Mag_Y','Mag_Z','MotionCounter'
]
print('reg34 rows (raw)', len(reg34_raw))

reg34_raw = reg34_raw.dropna()
print('reg34 rows after dropna (raw)', len(reg34_raw))
reg34_raw['Timestamp'] = pd.to_numeric(reg34_raw['Timestamp'], errors='coerce')
reg34_raw = reg34_raw.dropna(subset=['Timestamp'])
min_t_raw = reg34_raw['Timestamp'].min()
reg34_raw['Timestamp'] = reg34_raw['Timestamp'] - min_t_raw
print('reg34 rows after timestamp normalize (raw)', len(reg34_raw))

sos = butter(N=4, Wn=0.5, btype='high', output='sos')
BAap = sosfiltfilt(sos, median_filter(reg34_raw['Acc_Z'].to_numpy(dtype=float), size=3))
BAdv = sosfiltfilt(sos, median_filter(reg34_raw['Acc_X'].to_numpy(dtype=float), size=3))
BAml = sosfiltfilt(sos, median_filter(reg34_raw['Acc_Y'].to_numpy(dtype=float), size=3))
GAap = median_filter(reg34_raw['Acc_Z'].to_numpy(dtype=float), size=3) - BAap
ACCdv = reg34_raw['Acc_X'].to_numpy(dtype=float)
GYRdv = reg34_raw['Gyro_X'].to_numpy(dtype=float)
TotBA = np.sqrt(BAap**2 + BAdv**2 + BAml**2)
feature_raw = pd.DataFrame({'t': reg34_raw['Timestamp'], 'GAap': GAap, 'ACCdv': ACCdv, 'GYRdv': GYRdv, 'TotBA': TotBA})
print('feature rows (raw)', len(feature_raw))

bin_size = 60
parts_raw = [feature_raw.iloc[i:i+bin_size] for i in range(0, len(feature_raw), bin_size)]
if parts_raw:
    parts_raw.pop()
print('partitions (raw)', len(parts_raw))
