import numpy as np
import pandas as pd
import re
import gc
from config import Config
from preprocess import DATETIME_COLS
from utils import compute_flight_hash, get_time_split, read_debug_df, reduce_memory_usage

def build_features(df, cv=False):
    feature_transforms = [
        add_datetime_features,
        add_segment_features,
        add_frequentFlyer_carrier_features,
        add_marketingCarrier_cabinClass_stats, # transform near start lest memory blowup
        add_marketingCarrier_advanced_aggregations,
        add_duration_features,
        add_distance_features,
        add_price_features,
        unify_baggage_quantities,
        add_cabinClass_derivatives,
        add_city_matching_features,
        add_route_features,
        add_interaction_flags,
        add_group_relative_features,
        add_flight_hash_relative_features,
        add_minimal_group_stats,
        add_group_relative_interactions,
        selective_fillna,
        set_bool_to_cat,
        count_based_encode, # reduces categorical cardinalities
        add_entity_feature_aggregations,
        add_entity_selected_comparisons,
        add_entity_counts,
        exclude_leftover_artifacts,
        pca_transform,
    ]
    
    if cv: # indicate validation rows by removing 'selected'
        tr_idx, va_idx = get_time_split(df['requestDate'], df['ranker_id'])
        selected = df.loc[va_idx, 'selected'].copy(deep=True)
        df.loc[va_idx, 'selected'] = np.nan
        
    for f in feature_transforms:
        df = f(df)
        gc.collect()
        print(f"Transform done: {f.__name__}")

    # reassign 'selected'
    if cv: df.loc[va_idx, 'selected'] = selected
    
    df = reduce_memory_usage(df)
    df = df.copy()
    return df


def add_datetime_features(df):
    '''building on departureAt, arrivalAt columns'''
    datetime_cols = [c for c in DATETIME_COLS if c != 'requestDate']
    assert all(pd.api.types.is_datetime64_any_dtype(df[c]) for c in datetime_cols), \
        'Unexpected non-datetime dtype column present'

    start_end_cols = ["legs0_departureAt", "legs0_arrivalAt", "legs1_departureAt","legs1_arrivalAt"]
    # df['departure_WOY'] = df['legs0_departureAt'].dt.isocalendar().week.astype('uint8')
    for c in start_end_cols:
        df[c + '_DOW'] = df[c].dt.dayofweek.astype('category')
        df[c + '_hours'] = df[c].dt.hour.astype('Int8') #.fillna(-1)
        # df[c + '_month'] = df[c].dt.month.astype('category')
    
    hours_cols = [f"{c}_hours" for c in start_end_cols]
    new_c = [f"{c}_is_peak" for c in start_end_cols]
    df[new_c] = (
        (df[hours_cols] >= 6) & (df[hours_cols] <= 9) | \
        (df[hours_cols] >= 18) & (df[hours_cols] <= 21)
    ).astype('boolean')
    new_c = [f"{c}_is_red_eye" for c in start_end_cols] 
    df[new_c] = (df[hours_cols] <= 5).astype('boolean')
    
    day_cols = [f"{c}_DOW" for c in start_end_cols] 
    new_c = [f"{c}_is_weekend" for c in start_end_cols]
    df[new_c] = (df[day_cols].astype("Int8") >= 5).astype('boolean')
    
    for c in start_end_cols:
        day_c, hour_c, new_c = f'{c}_DOW', f'{c}_hours', f"{c}_is_business_hours"
        df[new_c] = ((df[day_c].astype("Int8") <= 5) \
            & ((df[hour_c] >= 8) & (df[hour_c] <= 18))).astype('boolean')
    
    df[hours_cols] = df[hours_cols].astype('category') #.fillna(-1)
    
    df['days_till_depart'] = ((
        df['legs0_departureAt_utc'] - df['requestDate']
    ).dt.total_seconds() / 86400).astype('float32') # .fillna(0)
    df['days_till_depart_raw'] = ((
        df['legs0_departureAt'] - df['requestDate']
    ).dt.total_seconds() / 86400).astype('float32') # .fillna(0)
    df['fast_depart'] = df['days_till_depart'] <= 1
    
    df['valid_departure'] = (df['days_till_depart'] >= 0.0).where(df['days_till_depart'].notna()).astype('boolean')
    # to rank in ascending later
    df.loc[(df['days_till_depart'] < 0), 'days_till_depart'] = df['days_till_depart'].max()
    df['has_return'] = (df['legs1_segmentCounts'] > 0).astype('boolean')
    df['valid_return'] = (
        ~df['has_return']
        | ((df['legs0_departureAt_utc'] < df['legs0_arrivalAt_utc'])
            & (df['legs0_arrivalAt_utc']< df['legs1_departureAt_utc']) 
        )
    ).astype('boolean')
    
    df['days_till_return'] = (
        (df['legs1_departureAt_utc'] - df['legs0_arrivalAt_utc']).dt.total_seconds() / 86400
    ) #.fillna(-1)
    df["short_trip"] = (df["days_till_return"] > 0) & (df["days_till_return"] <= 2)
    
    # groupwise deviation from mean outbound-departure/inbound-arrival
    cols = ['legs0_departureAt_utc','legs1_arrivalAt_utc']
    grouped_cols = df.groupby('ranker_id', sort=False)[cols]
    means = grouped_cols.transform('mean') # proxy for searchRoute's departureDate/arrivalDate
    df[['legs0_departureAt_deviation', 'legs1_arrivalAt_deviation']] = (
        (df[cols] - means) / pd.Timedelta(days=1)
    ).astype('float32').to_numpy()
    return df


def add_segment_features(df):
    count_cols = ["legs0_segmentCounts", "legs1_segmentCounts"]
    df["total_segmentCounts"] = df[count_cols].sum(axis=1).astype(np.uint8)
    # df["legs0_has_connection"] = (df["legs0_segmentCounts"] > 1).astype("boolean")
    # df["legs1_has_connection"] = (df["legs1_segmentCounts"] > 1).astype("boolean")
    df["legs0_direct"] = (df["legs0_segmentCounts"] == 1).astype("boolean")
    df["legs1_direct"] = (df["legs1_segmentCounts"] == 1).astype("boolean")
    df["both_direct"] = ((df["legs0_direct"] == 1) & (df["legs1_direct"] == 1)).astype("boolean")
    return df


def add_duration_features(df):
    dur_cols = [f'legs{i}_segments{j}_duration' for i in (0,1) for j in range(4)]
    df["max_segment_duration"] = df[dur_cols].max(axis=1).astype('float32')
    
    df['total_duration_hours'] = (df['legs0_duration'] + df['legs1_duration'].fillna(0)) \
                                .astype('float32')
    
    df['total_nonstop_hours'] = df[dur_cols].sum(axis=1).astype('float32') #.fillna(0)
    
    connection = df['total_duration_hours'] - df['total_nonstop_hours']
    df['total_connection_hours'] = connection.where(connection > 0, 0).astype('float32')
    df['total_nonstop_ratio'] = (df['total_nonstop_hours'] / (df['total_duration_hours'] + 1e-7)).astype('float32')
    df['legs0_duration_ratio'] = (df['legs0_duration'] / df['total_duration_hours']).astype('float32')
    
    # proxy for distance
    route_keys = ['legs0_segments0_departureFrom_airport_city_iata', 'legs0_segments-1_arrivalTo_airport_city_iata']
    df['legs0_route_min_duration'] = df.groupby(route_keys, sort=False, observed=False)['legs0_duration'] \
                                        .transform('min').astype('float32')
    route_keys = ['legs1_segments0_departureFrom_airport_city_iata', 'legs1_segments-1_arrivalTo_airport_city_iata']
    df['legs1_route_min_duration'] = df.groupby(route_keys, sort=False, observed=False)['legs1_duration'] \
                                        .transform('min').astype('float32')
    df['route_total_min_duration'] = (
        df['legs0_route_min_duration'] + df['legs1_route_min_duration'].fillna(0)
    ).astype('float32')
    return df

def add_distance_features(df):
    df['route_total_travel_distance'] = (
        df['legs0_travel_distance'] + df['legs1_travel_distance'].fillna(0)
    ).astype('float32')
    df['route_total_direct_distance'] = (
        df['legs0_direct_distance'] + df['legs1_direct_distance'].fillna(0)
    ).astype('float32')
    df['route_detour_ratio'] = (
        (df['route_total_travel_distance'] / df['route_total_direct_distance']) - 1.0
    ).replace([np.inf, -np.inf], np.nan).astype('float32')
    df['legs0_detour_ratio'] = (
        (df['legs0_travel_distance'] / df['legs0_direct_distance']) - 1.0
    ).replace([np.inf, -np.inf], np.nan).astype('float32')
    return df

def add_price_features(df):
    df['log_price'] = np.log1p(df['totalPrice']).astype('float32')
    df['log_taxes'] = np.log1p(df['taxes']).astype('float32')
    df['taxes_price_ratio'] = (df['taxes'] / df['totalPrice']) \
                            .replace([np.inf, -np.inf], np.nan).astype('float32')
    # nonstop duration as proxy for distance
    df['price_per_hour'] = (df['totalPrice'] / df['total_duration_hours']).replace([np.inf, -np.inf], np.nan).astype('float32')
    # df['log_price_per_hour'] = np.log1p(df['log_price_per_hour']).astype('float32') #.fillna(df['log_price_per_hour'].mean()))
    df['price_per_min_hour'] = (df['totalPrice'] / df['route_total_min_duration']).replace([np.inf, -np.inf], np.nan).astype('float32')
    # df['log_price_per_min_hour'] = np.log1p(df['log_price_per_min_hour']).astype('float32') #.fillna(df['log_price_per_min_hour'].mean()))
    df['price_per_km'] = (df['totalPrice'] / df['route_total_direct_distance']).replace([np.inf, -np.inf], np.nan).astype('float32')

    # cancel/exchange
    cols = ['miniRules0_monetaryAmount', 'miniRules1_monetaryAmount']
    df[cols] = df[cols].fillna(0.0)
    cols = ['miniRules0_statusInfos', 'miniRules1_statusInfos', 'pricingInfo_isAccessTP']
    df[cols] = df[cols].fillna(-1)
    df['cancel_penalty_ratio'] = (df['miniRules0_monetaryAmount'] / df['totalPrice']).astype(np.float32)
    df['exchange_penalty_ratio'] = (df['miniRules1_monetaryAmount'] / df['totalPrice']).astype(np.float32)
    df['free_cancellation'] = ((df['miniRules0_monetaryAmount'] == 0 ) & (df['miniRules0_statusInfos'] == 1)).astype('boolean')
    df['free_exchange'] = ((df['miniRules1_monetaryAmount'] == 0 ) & (df['miniRules1_statusInfos'] == 1)).astype('boolean')
    
    df = df.drop(['miniRules0_monetaryAmount', 'miniRules1_monetaryAmount'], axis=1)
    return df


def unify_baggage_quantities(df): # (1,2) -> pieces and >10 represents kg
    # read extra segment columns for baggage first
    qty_cols = [f'legs{i}_segments{j}_baggageAllowance_quantity'
            for i in (0,1) for j in range(4)]
    is_weight_cols = [f"legs{i}_segments{j}_baggageAllowance_weightMeasurementType"
            for i in (0,1) for j in range(4)]
    cols = qty_cols + is_weight_cols
    bag_df = pd.read_parquet(df.attrs['file_path'], columns=cols).astype(np.float32)
    if Config.DEBUG: 
        full = df.attrs['file_path'] == Config.full_path
        bag_df = read_debug_df(bag_df, full=full) 
        
    df.loc[:, cols] = bag_df.loc[df.index, cols]
        
    weight_cols = [f"legs{i}_segments{j}_baggageAllowance_weight" for i in (0,1) for j in range(4)]
    for qty_c, is_weight, weight_c in zip(qty_cols, is_weight_cols, weight_cols):
        df[weight_c] = df[qty_c].where(df[is_weight] == 1, df[qty_c] * 20) # convert to kg if quantity
        df[qty_c] = df[qty_c].mask(df[is_weight] == 0, np.nan) # set to NA quantity if weight
    
    df['min_baggage_kg'] = df[weight_cols].min(axis=1).fillna(0).astype('float32')
    df['avg_baggage_qty'] = df[qty_cols].mean(axis=1).fillna(0).astype('float32')
    df['min_baggage_quantity'] = df[qty_cols].min(axis=1).fillna(0).astype('float32')
    df['min_baggage_per_trip_day'] = (
        df['min_baggage_kg'] / np.ceil(df['days_till_return']).replace(0, 1)
    ).astype('float32')
    
    drop_cols = [c for c in (qty_cols + weight_cols + is_weight_cols) 
        if not (c.startswith('legs0_segments0') or c.startswith('legs1_segments0'))]
    df = df.drop(drop_cols, axis=1)
    return df

def add_cabinClass_derivatives(df):
    cols = [f'legs{i}_segments{j}_cabinClass' for i in (0,1) for j in range(4)]
    cc_df = pd.read_parquet(df.attrs['file_path'], columns=cols).astype(np.float32)
    if Config.DEBUG: 
        full = df.attrs['file_path'] == Config.full_path
        cc_df = read_debug_df(cc_df, full=full) 
    df.loc[:, cols] = cc_df.loc[df.index, cols]
    df['avg_cabinClass'] = df[cols].mean(axis=1).astype('float32')
    df['max_cabinClass'] = df[cols].max(axis=1).astype('float32')
    df['all_cabinClass_1'] = (df[cols] == 1).all(axis=1).astype('boolean')
    df['has_first_class'] = (df[cols] == 4).any(axis=1).astype('boolean')
    df = df.drop(cols, axis=1)
    return df


def add_frequentFlyer_carrier_features(df):
    df["frequentFlyer"] = "/" + df["frequentFlyer"].astype(str) + "/"
    cols = [
        f"legs{i}_segments{j}_marketingCarrier_code" for i in (0, 1) for j in range(4)
    ]
    mc_df = pd.read_parquet(df.attrs["file_path"], columns=cols).astype("category")
    if Config.DEBUG: 
        full = df.attrs['file_path'] == Config.full_path
        mc_df = read_debug_df(mc_df, full=full) 
        
    df.loc[:, cols] = mc_df.loc[df.index, cols]
    df["frequentFlyer_matches"] = np.zeros(len(df))
    for c in cols:
        val = "/" + df[c].astype(str) + "/"
        mask = (df[c].notna()) & (df[c].astype(str) != "")
        df["frequentFlyer_matches"] += np.nan_to_num(
            np.array(
                [
                    (_val in _ff) if _mask else False
                    for _ff, _val, _mask in zip(df["frequentFlyer"], val, mask)
                ],
                dtype=np.uint8,
            ),
            nan=0,
        )

    df["frequentFlyer_match_ratio"] = (
        df["frequentFlyer_matches"] / df["total_segmentCounts"].replace(0, 1)
    ).astype('float32')
    df["major_carrier_l0s0"] = (
        df["legs0_segments0_marketingCarrier_code"]
        .isin(["SU", "S7"])
        .fillna(False)
        .astype("boolean")
    )
    df['l0s0_same_carrier_code'] = (
        df['legs0_segments0_marketingCarrier_code'].astype('str') == df['legs0_segments0_operatingCarrier_code'].astype('str')
    ).astype('boolean')
    
    df['unique_carrier_count'] = df[cols].nunique(axis=1, dropna=True).astype('Int8')
    df['carrier_diversity_ratio'] = (
        df['unique_carrier_count'] / df[cols].notna().sum(axis=1).replace(0, 1)
    ).astype('float32')
    
    cols = [c for c in cols if c not in 
        ('legs0_segments0_marketingCarrier_code','legs1_segments0_marketingCarrier_code')]
    cols += ["frequentFlyer"]
    df.drop(cols, axis=1, inplace=True)
    return df

def add_city_matching_features(df):
    no_legs1 = df['legs1_departureAt'].isna()  # or duration == 0
    # match searchRoute departure cities
    df['l0s0_depart_match_search_to_src'] = (
        df['legs0_segments0_departureFrom_airport_city_iata'].astype(str) 
        == df['searchRoute_to_src'].astype(str)
    ).astype('boolean')
    df['l1s0_depart_match_search_fro_src'] = pd.Series(np.where(
        no_legs1,
        np.nan,
        df['legs1_segments0_departureFrom_airport_city_iata'].astype(str)
        == df['searchRoute_fro_src'].astype(str)
    ), index=df.index).astype('boolean')

    # match searchRoute arrival cities
    df['l0s-1_arrival_match_search_to_dst'] = (
        df['legs0_segments-1_arrivalTo_airport_city_iata'].astype(str) 
        == df['searchRoute_to_dst'].astype(str)
    ).astype('boolean')
    df['l1s-1_arrival_match_search_fro_dst'] = pd.Series(np.where(
        no_legs1,
        np.nan,
        df['legs1_segments-1_arrivalTo_airport_city_iata'].astype(str) 
        == df['searchRoute_fro_dst'].astype(str)
    ), index=df.index).astype('boolean')
    
    # same airport for outbound departure and inbound arrival
    df['l0s0_departure_match_l1s-1_arrival'] = pd.Series(np.where(
        no_legs1,
        np.nan,
        df['legs0_segments0_departureFrom_airport_iata'].astype(str) 
        == df['legs1_segments-1_arrivalTo_airport_iata'].astype(str)
    ), index=df.index).astype('boolean')

    # outbound arrival city same as inbound departure airport
    df['l0s-1_arrival_match_l1s0_departure'] = pd.Series(np.where(
        no_legs1,
        np.nan,
        df['legs0_segments-1_arrivalTo_airport_iata'].astype(str) 
        == df['legs1_segments0_departureFrom_airport_iata'].astype(str),
    ), index=df.index).astype('boolean')
    
    # country
    df['domestic_flight'] = (df['legs0_segments0_departureFrom_airport_country'].astype('str') \
                                == df['legs0_segments-1_arrivalTo_airport_country'].astype('str')) \
                            .astype('boolean')
    return df

def add_route_features(df):
    cols = [
        "searchRoute_to_src",
        "searchRoute_to_dst",
        "searchRoute_fro_src",
        "searchRoute_fro_dst",
    ]
    # note column-wise, still vectorised
    df["contains_capitals"] = df[cols].apply(lambda col: col.str.contains('MOW|LED'), axis=0) \
                                        .any(axis=1).astype('boolean')
    df["exact_round_trip"] = (
        df["l0s0_departure_match_l1s-1_arrival"]
        & df["l0s-1_arrival_match_l1s0_departure"]
    ).astype('boolean')
    popular_src_dst = ["MOW", "LED"]
    df["popular_route"] = (
        df["searchRoute_to_src"].astype('str').isin(popular_src_dst)
        & df["searchRoute_to_dst"].astype('str').isin(popular_src_dst)
        & (
            df["searchRoute_fro_src"].isna()
            | (
                df["searchRoute_fro_src"].astype('str').isin(popular_src_dst)
                & df["searchRoute_fro_dst"].astype('str').isin(popular_src_dst)
            )
        )
    ).astype('boolean')
    return df

def add_interaction_flags(df):
    # corporate policies
    df['corporate_policy_match'] = (df['corporateTariffCode'].notna() & (df['pricingInfo_isAccessTP'] == 1))
    df["corporate_vip"] = df["isVip"] & df["corporateTariffCode"].notna()
    return df
    

BASE_RANK_FEATURES = {
    'legs0_duration': 1,
    'total_nonstop_ratio': -1,
    'total_segmentCounts': 1,
    'total_duration_hours': 1,
    'legs0_segmentCounts': 1,
    'totalPrice': 1,
    'min_baggage_kg': -1,
    'avg_cabinClass': -1,
}

EXTENDED_RANK_FEATURES = {
    **BASE_RANK_FEATURES,
    'taxes_price_ratio': -1,
    'taxes' : -1,
    'avg_baggage_qty': -1,
    'total_connection_hours': 1,
    # 'max_segment_duration':1,
    'legs1_segmentCounts': 1,
    'legs1_duration': 1,
    'days_till_depart': -1,
    'price_per_hour': 1,
    # 'price_per_min_hour': 1,
    'price_per_km': 1,
    'exchange_penalty_ratio': 1,
    'cancel_penalty_ratio': 1,
    'frequentFlyer_matches': -1,
}

def add_group_relative_features(df):
    features = EXTENDED_RANK_FEATURES
    cols = [c for c in features if c in df.columns]
    primary_groups = df.groupby('ranker_id', sort=False)
    results = df[['ranker_id']].copy()
    for c in cols:
        ascending = features[c] == 1
        # rank
        new_c = f'group_rank_{c}'
        results[new_c] = (
            primary_groups[c].rank(method='dense', ascending=ascending, pct=False, na_option='keep').astype('float32') # NaNs
        )
        # percentile
        new_c = f'group_percentile_{c}'
        results[new_c] = primary_groups[c].rank(pct=True, ascending=ascending, na_option='keep').astype('float32')
    
        # z-score
        # new_c = [f'group_zscore_{c}' for c in cols]
        # means = grouped_cols.transform('mean')
        # stds = grouped_cols.transform('std').replace(0, 1).fillna(1)
        # df[new_c] = ((df[cols] - means) / (stds+1e-7)).astype('float32')
    results = results.drop('ranker_id', axis=1)
    df = pd.concat([df, results], axis=1, ignore_index=False)
    return df
    
def add_flight_hash_relative_features(df):
    if not Config.use_flight_hash: return df
    df['flight_hash'] = compute_flight_hash(df.index, path=df.attrs['file_path'])
    no_var = [    # exclude no variance artifacts
        'total_duration_hours',
        'days_till_depart',
        'legs0_duration',
        'price_per_hour',
        'price_per_min_hour',
    ]
    primary_key, secondary_key = 'ranker_id', ['ranker_id', 'flight_hash']
    features = BASE_RANK_FEATURES
    cols = [c for c in features if c not in no_var]
    primary_groups = df.groupby(primary_key, sort=False)
    secondary_group = df.groupby(secondary_key, sort=False)
    df['flight_hash_size'] = secondary_group['flight_hash'].transform('size').astype('float32')
    df['flight_hash_ratio'] = df['flight_hash_size'] / primary_groups['ranker_id'].transform('size').astype('float32')
    
    size_ranks = secondary_group['flight_hash'] \
            .count() \
            .groupby(primary_key, group_keys=False) \
            .rank(method='dense', ascending=False, pct=False, na_option='keep') \
            .astype('float32') \
            .rename('size_ranks')
    df['group_rank_flight_hash_size'] = df[secondary_key].merge(size_ranks, on=secondary_key, how='left')['size_ranks'] \
                                                            .astype('int32').to_numpy()
    
    for c in cols:
        ascending = features[c] == 1
        new_c = f'hash_rank_{c}'
        df[new_c] = (
            secondary_group[c].rank(method='dense', ascending=ascending, pct=False, na_option='keep').astype('float32') # NaNs
        )
    df['flight_hash_cheapest'] = df['hash_rank_totalPrice'] == 1
    
    df = df.drop('flight_hash', axis=1)
    return df
    
def add_minimal_group_stats(df):
    grouped = df.groupby("ranker_id", sort=False)
    df['log_group_size'] = np.log1p(grouped['ranker_id'].transform('size')).astype('float32')
    base_cols = ["total_duration_hours", "totalPrice"]
    for c in base_cols:
        for stat in ["mean", "std"]:
            new_c = f"group_{stat}_{c}"
            df[new_c] = grouped[c].transform(stat).astype('float32') #.fillna(0)

        new_c = f"group_range_{c}"
        
        df[new_c] = np.log1p(
            grouped[c].transform('max') - grouped[c].transform('min')
        ).astype('float32')

        new_c = f"{c}_ratio_over_min"
        minimum = grouped[c].transform("min")
        df[new_c] = ((df[c] - minimum) / minimum.replace(0, 1)).astype('float32')

    df['price_savings_duration_tradeoff'] = np.log1p(
        (df['totalPrice'] - grouped["totalPrice"].transform('min')).clip(lower=0) \
        / (df["total_duration_hours"] - grouped["total_duration_hours"].transform('min'))
    ).replace([np.inf, -np.inf], 0).astype('float32')
        
    df['duration_savings_price_tradeoff'] = np.log1p(
        (grouped["total_duration_hours"].transform('mean') - df["total_duration_hours"]).clip(lower=0) \
        / (df['totalPrice'] - grouped["totalPrice"].transform('mean'))
    ).replace([np.inf, -np.inf], 0).astype('float32')
    return df.copy()

def add_group_relative_interactions(df):
    # pareto front
    df['cheapest_fastest'] = (df['group_rank_totalPrice'] == 1) \
                                & (df['group_rank_total_duration_hours'] == 1)
    df['cheap_fast'] = (df['group_percentile_totalPrice'] < 0.1) \
                                & (df['group_percentile_total_duration_hours'] < 0.1)
    df['top3_cheapest'] = df['group_rank_totalPrice'] <= 3
    # show high importance across other submissions
    df['min_l0s0'] = (df['group_rank_legs0_segmentCounts'] == 1).astype('boolean')
    df['min_l1s0'] = (df['group_rank_legs1_segmentCounts'] == 1).astype('boolean')

    assert "group_percentile_totalPrice" in df.columns
    df["price_dur_interaction_mul"] = (
        df["group_percentile_totalPrice"] * df["group_percentile_total_duration_hours"] * 100
    ).astype('float32')
    df["price_dur_interaction_add"] = (
        df["group_percentile_totalPrice"] + df["group_percentile_total_duration_hours"]
    ).astype('float32')

    df["leg_dur_interaction_mul"] = (
        df["group_percentile_legs0_duration"] * df["group_percentile_legs1_duration"] * 100
    ).astype('float32')
    # df["leg_dur_interaction_add"] = (
    #     df["group_percentile_legs0_duration"] + df["group_percentile_legs1_duration"]
    # )
    df["price_seg_interaction_mul"] = (
        df["group_percentile_totalPrice"] * df["group_percentile_total_segmentCounts"] * 100
    ).astype('float32')
    
    df["cheaper_than_most"] = (df["group_percentile_totalPrice"] < 0.25).astype('boolean')
    df["legs0_cheapest_direct"] = ((df["legs0_direct"] == 1)
            & (df["group_rank_totalPrice"] == 1)).astype('boolean')
    df["legs0_shortest_direct"] = ((df["legs0_direct"] == 1) 
            & (df["group_rank_total_duration_hours"] == 1)).astype('boolean')
    return df


##################
# POSTPROCESSING #
##################

def selective_fillna(df):
    cols = [f'legs{leg}_segments0_seatsAvailable' for leg in (0,1)]
    # df[cols] = df[cols].fillna(df[cols].mean(axis=0))
    cols = [f'legs{leg}_segments0_baggageAllowance_weightMeasurementType' for leg in (0,1)]
    df[cols] = df[cols].fillna(-1).astype('category')
    # df['bySelf'] = df['bySelf'].fillna(-1).astype('boolean')
    # boolean categoricals
    # cols = [c for c in df.select_dtypes(include=['bool', 'boolean']).columns
        # if df[c].nunique(dropna=False) <= 3]
    # df[cols] = df[cols].fillna(False).astype('bool')
    return df

def set_bool_to_cat(df):
    cols = df.select_dtypes(include=['bool', 'boolean']).columns.tolist()
    df[cols] = df[cols].astype('category')
    return df

def exclude_leftover_artifacts(df):
    excluded = [
        "searchRoute",
        "totalPrice",
        "taxes",
        'profileId', # high variance
    ]
    # utc datetimes, raw IATAs and country codes
    remove_suffixes = ['_departureAt', '_arrivalAt', '_utc', '_country', '_city_iata']
    excluded.extend([c for c in df.columns \
        if any([str(c).endswith(suffix) for suffix in remove_suffixes])])
    # individual segment durations
    excluded.extend([c for c in df.columns if re.match(r'.*segments\d_duration$', c)])
    # save requestDate for time-aware splits
    excluded.extend([c for c in DATETIME_COLS 
        if c != 'requestDate' or not Config.use_time_split])
    excluded.extend([f"legs{leg}_segments{seg}_flightNumber" for leg in (0,1) for seg in range(4)])
    excluded.extend([f"legs{leg}_segments{seg}_departureFrom_airport_iata" for leg in (0,1) for seg in range(1, 4)])
    
    excluded = [c for c in excluded if c in df.columns]
    df = df.drop(excluded, axis=1)
    return df

def count_based_encode(df):
    if not Config.use_count_encoding: return df
    cat_cols = df.select_dtypes(include=['category']).columns
    for c in cat_cols:
        df[c] = df[c].astype('object')
        codes = df[c].value_counts(sort=False, normalize=False, dropna=False) \
                    .rank(method='dense', ascending=False).astype('Int32')
        df[c] = df[c].map(codes).astype('Int32')
    return df

#######################
# ENTITY AGGREGATIONS #
#######################

ENTITIES_TO_FEATURES = {
    ('companyID',): [    
        'totalPrice',
        'min_baggage_kg',
        'avg_cabinClass',
        'group_percentile_totalPrice',
        'group_percentile_total_duration_hours',
        'taxes_price_ratio',
        'cancel_penalty_ratio',
        'exchange_penalty_ratio',
        # 'corporate_policy_match',
        # 'legs0_direct',
        # 'legs0_departureAt_hours',
    ],
    ('profileId',): [
        'totalPrice',
        'min_baggage_kg',
        'avg_cabinClass',
        'group_percentile_totalPrice',
        'group_percentile_total_duration_hours',
        'cancel_penalty_ratio',
        'exchange_penalty_ratio',
    ],
    ('searchRoute_to_src','searchRoute_to_dst'): [
        'totalPrice',
        'total_segmentCounts',
    ],
    ('companyID', 'searchRoute_to_src','searchRoute_to_dst'): [
        'totalPrice',
        'total_duration_hours',
    ],
    ('profileId', 'searchRoute_to_src','searchRoute_to_dst'): [
        'totalPrice',
        'total_duration_hours',
    ],
    ('corporateTariffCode',): [
        'group_percentile_totalPrice',
        'taxes_price_ratio',
    ],
    ('legs0_segments0_marketingCarrier_code',): [
        'min_baggage_kg',
        'avg_cabinClass',
        'taxes_price_ratio',
    ],
    # ('legs0_segments0_aircraft_code',): [
    #     'totalPrice',
    # ],
}

def add_entity_feature_aggregations(df):

    # X_tr = df[df['selected'].notna()]
    # selected_df = X_tr[X_tr['selected'] == 1].copy(deep=True)
    ##### add z-score difference from selected subset's distributional mean #####
    # for entities in ENTITIES_TO_FEATURE:
    #     group = list(entities)
    #     grouped_selected = selected_df.groupby(group, sort=False, observed=False)
    #     group_name = '_'.join(group)
        
    #     for c in ENTITIES_TO_FEATURE[entities]:
    #         selected_mean = selected_df[c].mean()
    #         selected_std = selected_df[c].std()
            
    #         grp_count = grouped_selected[c].count()
    #         grp_means = grouped_selected[c].mean().where(grp_count > 1, selected_mean)
    #         grp_stds  = grouped_selected[c].std().where(grp_count > 1, selected_std)
            
    #         new_c = f'{group_name}_{c}_zscore_from_selected'
    #         # use .join instead of .map for multiple group keys, duplicate column names so col-index new dataframe
    #         means = df[group].join(grp_means, on=group)[c].fillna(selected_mean)
    #         stds = df[group].join(grp_stds, on=group)[c].replace(0, np.nan).fillna(selected_std)
    #         z = (df[c] - means) / (stds+1e-7)
    #         df[new_c] = np.clip(z, means - z_max * stds, means + z_max * stds).astype('float32')
    if not Config.train_test_aggregation: return df
    ##### add train-test wide stats #####
    for entities in ENTITIES_TO_FEATURES:
        group_name = '_'.join(entities)
        group = list(entities)
        grouped_selected = df.groupby(group, sort=False, observed=False)
        
        for c in ENTITIES_TO_FEATURES[entities]:
            agg_funcs = ['mean', 'min', 'max', 'count', 'std']
            _base_feature = c.removeprefix('group_percentile_')
            if EXTENDED_RANK_FEATURES[_base_feature] == 1:
                agg_funcs.extend([('q25', lambda x: x.quantile(0.25))])
            else: 
                agg_funcs.extend([('q75', lambda x: x.quantile(0.75))])    
            stats = grouped_selected[c].agg(agg_funcs)
            
            new_c = f'{group_name}_{c}_count_all'
            df[new_c] = df[group].merge(stats['count'].reset_index(), on=group, how='left')['count'] \
                                .fillna(0).astype('float32').to_numpy()
            
            for f in agg_funcs:
                if f == 'count': continue
                if isinstance(f, tuple): f = f[0]
                new_c = f'{group_name}_{c}_{f}_all'
                stats[f] = stats[f].where(stats['count'] >= 3, np.nan)
                _stat = df[group].merge(stats[f].reset_index(), on=group, how='left')[f]
                df[new_c] = _stat.fillna(_stat.mean()).astype('float32').to_numpy()
                
            df = df.copy()
            gc.collect()

    ##### add train-test wide z-scores #####
    z_max = 4
    for entities in ENTITIES_TO_FEATURES:
        group_name = '_'.join(entities)
        cols = ENTITIES_TO_FEATURES[entities]
        group = list(entities)
        
        mean_cols = [f'{group_name}_{c}_mean_all' for c in cols]
        means = df[mean_cols].values
        std_cols = [f'{group_name}_{c}_std_all' for c in cols]
        stds = (df[std_cols].replace(0, 1) + 1e-7).values
        
        z = (df[cols] - means) / stds
        new_c = [f'{group_name}_{c}_zscore_all' for c in cols]
        df[new_c] = z.clip(means - z_max * stds, means + z_max * stds, axis=1) \
                    .fillna(0.0).astype('float32')
    return df.copy()
    
def add_entity_selected_comparisons(df):
    ##### add percentile ranks to entity's selected group percentile features ##### 
    selected_df = df[df['selected'] == 1].copy()
    for entities in ENTITIES_TO_FEATURES:
        group_name = '_'.join(entities)
        group = list(entities)  # if len(entities) > 1 else entities[0]
        grouped_selected = selected_df.groupby(group, sort=False, observed=False)
        for c in ENTITIES_TO_FEATURES[entities]:
            if Config.use_group_selected_aggregation:
                stats = grouped_selected[c].agg(['count', 'mean', 'std'])
                stats['mean'] = stats['mean'].where(stats['count'] >= 3, np.nan)
                stats['std'] = stats['std'].where(stats['count'] >= 3, np.nan)
                # take selected for each group's selected options
                bias = df[group].merge(stats['mean'].reset_index(), on=group, how='left')['mean'] \
                            .astype('float32').to_numpy()
                bias = np.nan_to_num(bias, bias.mean())
                stds = df[group].merge(stats['std'].reset_index(), on=group, how='left')['std'] \
                            .astype('float32').to_numpy()
                stds = np.nan_to_num(stds, stds.mean())
                new_c = f'{group_name}_{c}_zscore_from_selected'
                denom = stds + 1e-7 # maxs - mins
            else: # take mean across all types of current entity
                stats = grouped_selected[c].agg(['count', 'min', 'max', 'mean'])
                stats['min'] = stats['min'].where(stats['count'] >= 3, np.nan)
                stats['max'] = stats['max'].where(stats['count'] >= 3, np.nan)
                bias = stats['min'].mean()
                maxs = stats['max'].mean()
                new_c = f'{group_name}_{c}_percentile_from_all_selected'
                denom = maxs - bias
                
            denom = np.where(denom == 0, 1, denom)
            df[new_c] = ((df[c] - bias) / denom).astype('float32')
            
            stats['mean'] = stats['mean'].where(stats['count'] >= 1, np.nan)
            new_c = f'{group_name}_{c}_selected_mean'
            df[new_c] = df[group].merge(stats['mean'].reset_index(), on=group, how='left')['mean'] \
                                    .fillna(stats['mean'].mean()).astype('float32').to_numpy()
        df = df.copy()
        gc.collect()
    return df.copy()

def add_entity_counts(df):
    entities = [
        ['searchRoute_to_src','searchRoute_to_dst'],
        ['corporateTariffCode'],
    ]
    selected_df = df[df['selected'] == 1].copy(deep=True)
    
    for group in entities:
        group_name = '_'.join(group)
        cols = [*group, 'ranker_id'] # ranker_id as placeholder/proxy for resulting counts
        group_counts = selected_df[cols].groupby(group, sort=False, observed=False).count().reset_index()
        new_c = f'{group_name}_selected_ratio'
        counts = df[group].merge(group_counts, on=group, how='left')['ranker_id']
        df[new_c] = (counts / counts.sum()).astype('float32').to_numpy()
        df[new_c] = df[new_c].fillna(df[new_c].mean())
    return df

def add_marketingCarrier_cabinClass_stats(df):
    selected_df = df[df['selected'] == 1].copy(deep=True)
    
    mc_cols = [f"legs{i}_segments{j}_marketingCarrier_code" for i in (0, 1) for j in range(4)]
    cc_cols = [f"legs{i}_segments{j}_cabinClass" for i in (0, 1) for j in range(4)]
    tmp_df = pd.read_parquet(df.attrs["file_path"], columns=mc_cols+cc_cols).astype("category")
    if Config.DEBUG: 
        full = df.attrs['file_path'] == Config.full_path
        tmp_df = read_debug_df(tmp_df, full=full)
    tmp_df = tmp_df.loc[selected_df.index]
    
    # flatten to ith_marketingCarrier : ith_cabinClass
    tmp_df = pd.concat(
        [tmp_df[[mc, cc]].rename(columns={mc: 'carrier', cc: 'class'})
            for mc, cc in zip(mc_cols, cc_cols)],
        ignore_index=True
    )
    
    tmp_df['class'] = tmp_df['class'].astype('float32')
    gc.collect()

    for mc_key in ('legs0_segments0_marketingCarrier_code', 'legs1_segments0_marketingCarrier_code'): 
        mean = tmp_df.groupby('carrier', sort=False, observed=False)['class'].mean()
        mean_cabinClass = df[mc_key].map(mean)
        new_c = f'{mc_key}_mean_cabinClass_selected'
        df[new_c] = mean_cabinClass.fillna(mean_cabinClass.mean()).astype('float32')
    # stat = grouped['class'].agg(lambda x: pd.Series.mode(x)[0] if not pd.Series.mode(x).empty else None)
    # df['l0s0_marketingCarrier_mode_cabinClass_selected'] = df[join_key].map(stat).fillna(1).astype('float32')
    return df
    
def add_marketingCarrier_advanced_aggregations(df):
    mc_cols = [f"legs{i}_segments{j}_marketingCarrier_code" for i in (0, 1) for j in range(4)]
    read_cols = [c for c in mc_cols if c not in df.columns]
    mc_df = pd.read_parquet(df.attrs["file_path"], columns=read_cols).astype("category")
    if Config.DEBUG: 
        full = df.attrs['file_path'] == Config.full_path
        mc_df = read_debug_df(mc_df, full=full) 
    df.loc[:, read_cols] = mc_df.loc[df.index, read_cols]
    
    id_cols = ['companyID', 'profileId', 'ranker_id']
    # flattened marketingCarrier columns as `value` column, duplicate feature cols (`id_vars`)
    unpivoted_df = pd.melt(
        df.loc[df['selected'] == 1, id_cols+mc_cols],
        id_vars=id_cols, value_vars=None, value_name='carrier'
    ).drop('variable', axis=1)
    counts = unpivoted_df.groupby('carrier', sort=False, observed=False)['profileId'].count()
    for mc_key in ('legs0_segments0_marketingCarrier_code', 'legs1_segments0_marketingCarrier_code'):
        ##### popularity counts per leg #####
        new_c = f'{mc_key}_log_selected_frequency'
        df[new_c] = np.log1p(df[mc_key].map(counts)).astype('float32')
        df[new_c] = df[new_c].fillna(df[new_c].mean())
            
        ##### entity selection rates #####
        for group in ('companyID', 'profileId'):
            # new_c = f'l0s0_marketingCarrier_{group}_diversity'
            # counts = unpivoted_df.groupby('value', sort=False, observed=False)['companyID'].nunique()
            # total_counts = df['companyID'].nunique()
            # df[new_c] = (df[join_key].map(counts).fillna(0) / total_counts).astype('float32')
            
            group_key = [group, mc_key]
            grp_mc_counts = unpivoted_df \
                .groupby([group, 'carrier'], sort=False, observed=False)['ranker_id'] \
                .count().reset_index() \
                .rename({'carrier': mc_key}, axis=1)
            mc_counts = df[group_key] \
                .merge(grp_mc_counts, on=group_key, how='left')['ranker_id']
            mc_counts = mc_counts.where(mc_counts >= 3, np.nan).to_numpy()
            
            grp_counts = unpivoted_df.groupby(group, sort=False, observed=False)[group].count().replace(1, np.nan)
            total_counts = df[group].map(grp_counts)
            total_counts = total_counts.where(total_counts >= 3, np.nan) \
                                        .replace(0, 1).fillna(1)

            new_c = f'{mc_key}_{group}_selection_rate'
            df[new_c] = (mc_counts / total_counts).astype('float32')
            df[new_c] = df[new_c].fillna(df[new_c].mean())
    df = df.drop(read_cols, axis=1)
    return df

def _get_pca_plots(df, var_ratio, cum_var):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.bar(range(1, len(var_ratio) + 1), var_ratio, alpha=0.6, label='Individual Variance')
    plt.plot(range(1, len(cum_var) + 1), cum_var, marker='o', color='r', label='Cumulative Variance')
    plt.axhline(y=0.9, color='g', linestyle='--', label='90% Threshold')
    plt.xlabel('Principal Component')
    plt.ylabel('Explained Variance Ratio')
    plt.title('Scree Plot')
    plt.legend()
    plt.grid(True)
    if not Config.IS_NB: plt.savefig('pca_scree.png')
    df = df[df['selected'].notna()]
    
    # Scatter plot of first two PCs (colored by department)
    plt.subplot(1, 2, 2)
    for selected in (0,1):
        mask = df['selected'] == selected
        plt.scatter(df[mask]['PC1'], df[mask]['PC2'], label=selected, alpha=0.7)
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.title('PCA Scatter Plot (Train Data)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    if not Config.IS_NB: plt.savefig('pca_clusters.png')
        
def pca_transform(df, cum_var_threshold=0.999):
    if not Config.use_pca: return df
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    numerical_cols = [c for c in df.select_dtypes(include=[np.number]).columns.tolist() \
        if c not in ('selected', 'ranker_id', 'Id')]
    df.loc[:, numerical_cols] = df[numerical_cols].replace([np.inf, -np.inf], np.nan)
    all_nan_cols = df.columns[df.isna().all()]
    assert len(all_nan_cols) == 0
    numerical_cols = [c for c in numerical_cols if c not in all_nan_cols]
    
    # impute and scale
    imputer = SimpleImputer(strategy='mean')
    df[numerical_cols] = imputer.fit_transform(df[numerical_cols])
    del imputer; gc.collect() # transform test and delete immediately
    standard_scaler = StandardScaler()
    df[numerical_cols] = standard_scaler.fit_transform(df[numerical_cols])
    del standard_scaler; gc.collect()

    # estimate ideal number of pca components
    pca = PCA()
    pca.fit(df[numerical_cols])
    explained_variance_ratio = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance_ratio)
    del pca; gc.collect()

    n_components = np.argmax(cumulative_variance >= cum_var_threshold) + 1 if np.any(cumulative_variance >= cum_var_threshold) else len(numerical_cols)
    print(f"Selected n_components: {n_components} out of {len(numerical_cols)} (explains >= {cum_var_threshold*100}% variance)")
    
    # transform
    pca_columns = [f'PC{i+1}' for i in range(n_components)]
    pca = PCA(n_components=n_components)
    df_pca = pca.fit_transform(df[numerical_cols])
    df.drop(columns=numerical_cols, axis=1, inplace=True)
    df[pca_columns] = df_pca
    _get_pca_plots(df, explained_variance_ratio, cumulative_variance)
    gc.collect()
    return df

