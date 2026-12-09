import streamlit as st
import os
import pandas as pd
import geojson
import matplotlib.pyplot as plt
import numpy as np
import json


def write_text_from_file(filename, head_lines_to_skip=0):
    """
    Write text from 'filename' into streamlit.
    Skip a few lines at the top of the file using head_lines_to_skip.
    """
    # Open the file and read in the contents,
    # skipping a few lines at the top if required.
    with open(filename, 'r', encoding="utf-8") as f:
        text_to_print = f.readlines()[head_lines_to_skip:]

    # Turn the list of all of the lines into one long string
    # by joining them up with an empty '' string in between each pair.
    text_to_print = ''.join(text_to_print)

    # Write the text in streamlit.
    st.markdown(f"""{text_to_print}""")


def load_region_lookup():
    """Lookup for region display names and file names."""
    f = 'region_filename_lookup.csv'
    p = os.path.join('data', f)
    df_region_lookup = pd.read_csv(p)
    return df_region_lookup


def load_data_columns(region_type):
    f = f'columns_collated_data_regional_{region_type}.csv'
    p = os.path.join('data', f)
    cols_list = pd.read_csv(p).squeeze().tolist()
    return cols_list


def load_data_demographics(region_type, df_units, cols_to_load=None):
    p = os.path.join('data', f'collated_data_regional_{region_type}.csv')
    df_demog = pd.read_csv(p, index_col=0, usecols=cols_to_load)
    # Drop missing data:
    # (this is particularly aimed at the Welsh areas when the
    # region type is ISDN, as there isn't an ISDN label for Wales.)
    df_demog = df_demog.dropna(axis='rows')
    # Convert proportions (0 -> 1) to percentages (0 -> 100)
    # to match the IMD.
    cols_prop = [c for c in df_demog if 'proportion' in c]
    df_demog[cols_prop] = df_demog[cols_prop] * 100.0

    if region_type == 'LSOA':
        # Rename index to 'lsoa':
        df_demog.index.name = 'lsoa'
    else:
        pass

    names_are_postcodes = (('_ivt_' in region_type) | ('_mt_' in region_type))
    if names_are_postcodes:
        # The data is saved with stroke unit postcodes as the only
        # identifier. Load in a postcode-name lookup for display.
        cols_to_merge = ['Stroke Team', 'SSNAP name']
        df_demog = pd.merge(
            df_units[cols_to_merge], df_demog,
            left_index=True, right_index=True, how='right'
            )
    else:
        pass
    return df_demog


def load_data_units():
    p = os.path.join('data', 'stroke_hospitals_2022.csv')
    df = pd.read_csv(p, index_col='Postcode')
    return df


def load_region_outlines(region_type):
    outline_filename = f'{region_type}_latlong_webmerc_englandwales_5000_grid_outlines.json'
    p = os.path.join('data', outline_filename)
    with open(p, 'r') as f:
        gj = geojson.load(f)
    return gj


def load_grid_df():
    f = 'lsoa2011_webmerc_englandwales_5000_grid_df.csv'
    p = os.path.join('data', f)
    # Use converters to turn proportion data from strings to lists.
    converters = {
        'label_props': lambda x: (
            x.replace("'", '').replace(',', '')[1:-1].split()),
        'area_props': lambda x: [float(f.replace(',', '')) for f in x[1:-1].split()]
    }
    df_props = pd.read_csv(p, index_col=0, converters=converters)

    # Remove cells that are under 50% full:
    df_props = df_props[df_props['prop_cell_covered'] >= 0.5]
    return df_props


def load_grid_dict():
    f = 'lsoa2011_webmerc_englandwales_5000_grid_dict.json'
    p = os.path.join('data', f)
    with open(p, 'r') as f:
        transform_dict = json.load(f)
    return transform_dict


def load_grid_bounds():
    f = 'lsoa2011_webmerc_englandwales_5000_grid_bounds.csv'
    p = os.path.join('data', f)
    bounds = pd.read_csv(p).squeeze().tolist()
    return bounds


def load_region_outlines_old(outline_name):
    lookup_dict = {
        'Ambulance service': {
            'outline_file': './data/outline_ambulance_service.geojson',
            'outline_names_col': 'ambulance_service'
            },
        'Closest IVT unit': {
            'outline_file': './data/outline_closest_ivt_unit.geojson',
            'outline_names_col': 'closest_ivt_unit'
            },
        'Closest MT unit': {
            'outline_file': './data/outline_closest_mt_unit.geojson',
            'outline_names_col': 'closest_mt_unit'
            },
        'Closest MT transfer': {
            'outline_file': './data/outline_closest_mt_transfer.geojson',
            'outline_names_col': 'closest_mt_transfer'
            },
        'ICB (England) & LHB (Wales)': {
            'outline_file': './data/outline_icb_lhb.geojson',
            'outline_names_col': 'icb_lhb'
            },
        'ISDN': {
            'outline_file': './data/outline_isdn.geojson',
            'outline_names_col': 'isdn'
            },
        'LAD': {
            'outline_file': './data/outline_LAD22NM.geojson',
            'outline_names_col': 'LAD22NM'
            },
    }

    outline_file = lookup_dict[outline_name]['outline_file']
    outline_names_col = lookup_dict[outline_name]['outline_names_col']

    gdf_catchment_lhs = geopandas.read_file(outline_file)
    # Convert to British National Grid:
    gdf_catchment_lhs = gdf_catchment_lhs.to_crs('EPSG:27700')
    # st.write(gdf_catchment['geometry'])
    # # Make geometry valid:
    # gdf_catchment['geometry'] = [
    #     make_valid(g) if g is not None else g
    #     for g in gdf_catchment['geometry'].values
    #     ]
    gdf_catchment_rhs = gdf_catchment_lhs.copy()

    # Make colour transparent:
    gdf_catchment_lhs['colour'] = 'rgba(0, 0, 0, 0)'
    gdf_catchment_rhs['colour'] = 'rgba(0, 0, 0, 0)'
    # Make a dummy column for the legend entry:
    gdf_catchment_lhs['outline_type'] = outline_name
    gdf_catchment_rhs['outline_type'] = outline_name
    return outline_names_col, gdf_catchment_lhs, gdf_catchment_rhs