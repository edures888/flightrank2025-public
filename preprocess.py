import numpy as np
import pandas as pd
import re
import gc
import itertools
from config import Config
from utils import calculate_haversine_separation, extract_raw_labels, read_debug_df, reduce_memory_usage

def run_preprocessing(df):
    preproc_transforms = [
        enforce_categorical,
        encode_searchRoute_features,
        encode_numerical_hours,
        add_segment_counts,
        fix_mixed_type_columns,
        add_airport_cols,
        # assign_last_segment_cols,
        # add_airport_city_cols,
        convert_to_datetime,
        adjust_datetime_timezone_offsets,
        add_pricing_labels,
    ]
    for f in preproc_transforms:
        df = f(df)
        print(f'Transform done: {f.__name__}')
        gc.collect()
    
    df = reduce_memory_usage(df)
    df = df.copy()
    return df

def get_base_dataframe(test=False, full=False):
    cols = [
        'nationality',
        'corporateTariffCode',
        'ranker_id',
        'searchRoute',
        'frequentFlyer',
        'requestDate', # ISO
        'totalPrice', 'taxes',
        'legs0_departureAt', 'legs0_arrivalAt', 'legs0_duration',
        'legs1_departureAt', 'legs1_arrivalAt', 'legs1_duration',
        'miniRules0_monetaryAmount', "miniRules0_statusInfos", 
        'miniRules1_monetaryAmount', "miniRules1_statusInfos",
        'pricingInfo_isAccessTP',
        'selected',
        'isVip', # bool
        'isAccess3D', # bool 
        'sex',
        # 'bySelf',
    ]
    if Config.use_id_aggregation: cols.extend(['companyID', 'profileId'])

    # segments0 cols first
    segments_cols = [
        'legs{leg}_segments0_operatingCarrier_code', # same as marketingCarrier mostly
        'legs{leg}_segments0_aircraft_code',
        'legs{leg}_segments0_seatsAvailable',
        'legs{leg}_segments0_baggageAllowance_weightMeasurementType',
        # 'legs{leg}_segments0_baggageAllowance_quantity',
        # 'legs{leg}_segments0_arrivalTo_airport_city_iata',
        # 'legs{leg}_segments0_departureFrom_airport_iata',
        # 'legs{leg}_segments0_cabinClass',
        # 'legs{leg}_segments0_marketingCarrier_code',
    ]
    cols.extend([c.format(leg=i) for c in segments_cols for i in range(2)])

    # all segments cols
    all_segments_cols = [
        'legs{leg}_segments{seg}_duration',
        "legs{leg}_segments{seg}_departureFrom_airport_iata",
        "legs{leg}_segments{seg}_flightNumber",
        # 'legs{leg}_segments{seg}_arrivalTo_airport_iata', # simplify to a single last segment arrivalTo
        # 'legs{leg}_segments{seg}_arrivalTo_airport_city_iata',
    ]
    cols.extend([c.format(leg=i, seg=j) for c in all_segments_cols
                    for i in range(2) for j in range(4)])
    
    if full:
        path = Config.full_path
    elif test:
        path = Config.test_path
    else:
        path = Config.train_path
    
    if test or full: cols += ['Id']
    if test and not full: cols.remove('selected')
    df = pd.read_parquet(path, columns=cols)
    df.attrs['file_path'] = path

    if Config.DEBUG: df = read_debug_df(df, full=full)

    print(f'Read {len(cols)} cols with {len(df)} rows') # 52 cols approx 30GiB
    df = reduce_memory_usage(df)
    return df

###################################
# Preprocessing for base features #
###################################

def enforce_categorical(df):
    col_suffixes = [
        'companyID',
        'profileId',
        'corporateTariffCode',
        'nationality',
        'sex',
    ]
    cols = [c for c in df.columns if any([suffix in c for suffix in col_suffixes])]
    df[cols] = df[cols].astype('category')
    return df

def encode_searchRoute_features(df):
    '''Chunk searchRoute MOWLED/LEDMOW into component strings'''
    if 'searchRoute' not in df.columns: return df
    searchRoute = df['searchRoute'].str.split('/', n=1, expand=True)
    searchRoute_to, searchRoute_fro = searchRoute[0], searchRoute[1]
    df['searchRoute'] = df['searchRoute'].astype('category') # save memory
    df['searchRoute_to_src'] = searchRoute_to.str[:3].astype('category')
    df['searchRoute_to_dst'] = searchRoute_to.str[-3:].astype('category')
    df['searchRoute_fro_src'] = searchRoute_fro.str[:3].astype('category')
    df['searchRoute_fro_dst'] = searchRoute_fro.str[-3:].astype('category')
    return df

def encode_numerical_hours(df):
    '''convert object (duration str) -> hours (float32)'''
    dur_cols = [c for c in df.columns if 'duration' in c]
    days_pattern = re.compile(
        r'^(?:' # whole string start
        r'(\d+)\.' # optional “D.”
        r')?'
        r'(\d{1,2}:\d{2}:\d{2}(?:\.\d{1,6})?)$' # HH:MM:SS
    )
    replacement = lambda m: f"{m.group(1) or 0} days {m.group(2)}"

    for c in dur_cols:
        df[c] = df[c].astype(str).str.replace(days_pattern, replacement, regex=True)
        # errors for no-return entries on leg1_duration
        df[c] = (pd.to_timedelta(df[c], errors='coerce').dt.total_seconds() / 3600) \
                    .fillna(0).astype('float32').to_numpy()
    return df


def add_segment_counts(df):
    for leg in (0, 1):
        dur_cols = [f"legs{leg}_segments{i}_duration" for i in range(4)]
        dur_cols = [c for c in dur_cols if c in df.columns]
        iata_cols = [
            f"legs{leg}_segments{i}_departureFrom_airport_iata" for i in range(4)
        ]
        iata_cols = [c for c in iata_cols if c in df.columns]
        flightnum_cols = [f"legs{leg}_segments{i}_flightNumber" for i in range(4)]
        # flight may have segment but either duration or iata could be missing
        df[f"legs{leg}_segmentCounts"] = (
            (
                ((df[flightnum_cols].notna()) | (df[dur_cols].notna()))
                | (df[iata_cols].notna())
            )
            .sum(axis=1)
            .fillna(0)
        )
    return df

def fix_mixed_type_columns(df):
    col_suffixes = [
        'aircraft_code',
        'operatingCarrier_code', 
        'marketingCarrier_code',
        'departureFrom_airport_iata',
        'arrivalTo_airport_'
    ]
    cols = [c for c in df.columns if any([suffix in c for suffix in col_suffixes])]
    for c in cols: df[c] = df[c].astype('category')
    return df

def add_airport_cols(df):
    # read columns separately to prevent minimise memory blowup
    cols, to_drop = [], []
    for leg, seg in list(itertools.product((0,1), range(4))):
        cols.extend([
            f'legs{leg}_segments{seg}_arrivalTo_airport_iata',
            f'legs{leg}_segments{seg}_arrivalTo_airport_city_iata'
        ])
    iata_df = pd.read_parquet(df.attrs['file_path'], columns=cols) \
                .astype('string')
    if Config.DEBUG: 
        full = df.attrs['file_path'] == Config.full_path
        iata_df = read_debug_df(iata_df, full=full)
    df.loc[:, cols] = iata_df.loc[df.index, cols] # align index
    
    ##### assign final segment airport cols as `segments-1` #####
    rows = np.arange(len(df))
    for i in (0,1):
        last_seg = (df[f'legs{i}_segmentCounts'] - 1).fillna(0).astype(np.int8).to_numpy()
        has_seg = last_seg >= 0
        for suffix in ['_arrivalTo_airport_iata','_arrivalTo_airport_city_iata']:
            src_cols = [f'legs{i}_segments{j}{suffix}' for j in range(4)]
            leg_arr = df[src_cols].to_numpy()  # (n, 4)
            out = np.full(len(df), np.nan, dtype='object')
            out[has_seg] = leg_arr[rows[has_seg], last_seg[has_seg]]

            new_c = f'legs{i}_segments-1{suffix}'
            df[new_c] = out
            df[new_c] = df[new_c].astype('category')
    to_drop += cols # final arrival iatas kept in `segments-1`

    # read external airport columns
    cols_dtypes = {
        'IATA' : 'string',
        'City_IATA': 'string',
        'Country_CodeA2': 'string',
        'GeoPointLat': 'float32',
        'GeoPointLong': 'float32',
    }
    ap_df = pd.read_csv(Config.airport_iata_path, usecols=list(cols_dtypes.keys()), dtype=cols_dtypes) \
                .drop_duplicates(subset='IATA')

    ##### Departure columns contain only airport IATA --> get City IATA and Country code #####
    key_cols = [f'legs{i}_segments0_departureFrom_airport_iata' for i in (0,1)]
    # add city IATAs of segments0 departures
    for c in key_cols:
        assert c.endswith('airport_iata')
        c_new = f'{c.removesuffix("iata")}city_iata'
        df[c_new] = df[[c]].merge(ap_df, left_on=c, right_on='IATA', how='left') \
                            ['City_IATA'].astype('category').to_numpy()
                            
    # add first and last countries
    for c in ['legs0_segments0_departureFrom_airport_iata', 'legs0_segments-1_arrivalTo_airport_iata']:
        c_new = f'{c.removesuffix("iata")}country'
        df[c_new] = df[[c]].merge(ap_df, left_on=c, right_on='IATA', how='left') \
                            ['Country_CodeA2'].astype('category').to_numpy()
                            
    ##### calculate segment travel distances (km) #####    
    for leg, seg in list(itertools.product((0, 1), range(4))):
        prefix = f'legs{leg}_segments{seg}'
        src_c = prefix + '_departureFrom_airport_iata'
        dst_c = prefix + '_arrivalTo_airport_iata'

        src = df[[src_c]].merge(ap_df, left_on=src_c, right_on='IATA', how='left') \
                            [['GeoPointLat', 'GeoPointLong']].astype('float32')
        dst = df[[dst_c]].merge(ap_df, left_on=dst_c, right_on='IATA', how='left') \
                            [['GeoPointLat', 'GeoPointLong']].astype('float32')
            
        c_new = f'legs{leg}_segments{seg}_distance'
        df[c_new] = calculate_haversine_separation(
            src['GeoPointLat'], src['GeoPointLong'],
            dst['GeoPointLat'], dst['GeoPointLong'],
        ).fillna(0).astype('float32').to_numpy()
        
        if (leg,seg) != (0, 0): to_drop.append(c_new)
    
    ##### calculate leg travel distances (km) #####
    for leg in (0, 1):
        segments = [f'legs{leg}_segments{seg}_distance' for seg in range(4)]
        df[f'legs{leg}_travel_distance'] = df[segments].sum(axis=1).fillna(0).astype('float32')
    
    ##### calculate leg direct distances (km) ##### 
    for leg in (0, 1): 
        src_c = f'legs{leg}_segments0_departureFrom_airport_iata'
        dst_c = f'legs{leg}_segments-1_arrivalTo_airport_iata'
        
        src = df[[src_c]].merge(ap_df, left_on=src_c, right_on='IATA', how='left') \
                            [['GeoPointLat', 'GeoPointLong']].astype('float32')
        dst = df[[dst_c]].merge(ap_df, left_on=dst_c, right_on='IATA', how='left') \
                            [['GeoPointLat', 'GeoPointLong']].astype('float32')
                            
        c_new = f'legs{leg}_direct_distance'
        df[c_new] = calculate_haversine_separation(
            dst['GeoPointLat'], dst['GeoPointLong'],
            src['GeoPointLat'], src['GeoPointLong'],
        ).fillna(0).astype('float32').to_numpy()
        
    df.drop(to_drop, inplace=True, axis=1)
    del iata_df; del ap_df; gc.collect()
    return df

DATETIME_COLS = [  # DATETIME64 COLUMNS
    "requestDate",
    "legs0_departureAt",
    "legs0_arrivalAt",
    "legs1_departureAt",
    "legs1_arrivalAt",
]

def convert_to_datetime(df):
    cols = [c for c in DATETIME_COLS if c in df.columns]
    df[cols] = df[cols].astype('datetime64[ns]')
    # df[cols] = pd.to_datetime(df[cols], errors='coerce')
    return df

def adjust_datetime_timezone_offsets(df):
    cols_dtypes = {'UTC_Offset_Hours': 'float32', 'IATA' : 'category'}
    ap_df = pd.read_csv(Config.airport_iata_path, usecols=list(cols_dtypes.keys()), dtype=cols_dtypes) \
                .drop_duplicates(subset='IATA')
    
    iata_offset_dict = dict(zip(ap_df['IATA'], ap_df['UTC_Offset_Hours']))
    iata_offset_dict[np.nan] = np.nan
    cols_map = {
        'legs0_departureAt': 'legs0_segments0_departureFrom_airport_iata',
        'legs0_arrivalAt': 'legs0_segments-1_arrivalTo_airport_iata',
        'legs1_departureAt': 'legs1_segments0_departureFrom_airport_iata',
        'legs1_arrivalAt': 'legs1_segments-1_arrivalTo_airport_iata',
    }
    offsets = None
    for c_ref, c_key in cols_map.items():
        offsets = df[c_key].map(iata_offset_dict).fillna(0)
        # only shift time, without storing TZ
        offsets = pd.to_timedelta(offsets, unit='h', errors='coerce').fillna(0).to_numpy()
        c_new = f'{c_ref}_utc'
        df[c_new] = df[c_ref] - offsets
    df['legs0_timezone_difference'] = (
        df['legs0_segments0_departureFrom_airport_iata'].map(iata_offset_dict).fillna(0) \
        - df['legs0_segments-1_arrivalTo_airport_iata'].map(iata_offset_dict).fillna(0) \
    )
    df['legs0_large_timezone_difference'] = df['legs0_timezone_difference'].abs() >= 6
    return df

def add_pricing_labels(df):
    # import os
    # if not os.path.isfile(Config.labels_path): extract_raw_labels()
    labels_df = pd.read_parquet(Config.labels_path).drop_duplicates(subset=['ranker_id', 'row_id'])
    if Config.DEBUG: labels_df = labels_df.head((len(df)))
    
    # intra group row ordering
    df['row_id'] = (df.groupby('ranker_id', sort=False).cumcount() + 1).to_numpy()
    # attrs, index = df.attrs, df.index
    keys = ['ranker_id', 'row_id']
    assert not labels_df.duplicated(subset=keys).any()
    cols = ['labels', 'category']
    df[cols] = df[keys].merge(labels_df, on=keys, how='left')[cols].to_numpy()
    # df.attrs = attrs
    # assert index.equals(df.index)
    df['category'] = df['category'].fillna(-1) 
    df['label_count'] = df['labels'].map(lambda x: len(x) if isinstance(x, (np.ndarray, list, tuple)) else 0) \
                                    .astype('uint8').to_numpy()
    df['has_labels'] = df['label_count'] >= 1
    df.drop(columns=['row_id', 'labels'], inplace=True, axis=1)
    return df
