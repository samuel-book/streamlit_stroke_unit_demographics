"""
All of the content for the Inputs section.
"""
# Imports
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt  # for colour maps
import cmasher as cmr  # for additional colour maps
# from importlib_resources import files
# from plotly.express.colors import named_colorscales
from math import log10, floor

# import stroke_maps.load_data


def select_region(df_region_lookup, ind=1, include_lsoa=True, select_label=''):
    # Pick the region type to plot:
    regions_to_use = ['ambulance_service', 'closest_ivt_unit',
                      'closest_mt_unit', 'closest_mt_transfer', 'icb_lhb',
                      'isdn']
    if include_lsoa:
        regions_to_use.append('LSOA')
    else:
        pass
    m = df_region_lookup['collated_name'].isin(regions_to_use)
    region_options = df_region_lookup.loc[m, 'display_name'].tolist()
    if include_lsoa:
        pass
    else:
        region_options = ['None'] + region_options
    # User selection:
    region_type_str = st.selectbox(
        select_label,
        region_options,
        index=ind  # index of default option
        )
    # Convert display name to collated data name:
    if region_type_str in df_region_lookup['display_name'].tolist():
        m = df_region_lookup['display_name'] == region_type_str
        region_coll = df_region_lookup.loc[m, 'collated_name'].values[0]
        region_outline = df_region_lookup.loc[m, 'outline_name'].values[0]
    else:
        region_coll = None
        region_outline = None
    return (region_type_str, region_coll, region_outline)


def make_colourbar_display_string(cmap_name, char_line='█', n_lines=20):
    """
    Make a long string with LaTeX-formatted colours from a cmap.

    e.g. have a string of these blocks ████████████████████ with
    each block a different colour. Sample the colours from the
    colour map.

    Inputs
    ------
    cmap_name - str. Name of the plt or cmasher colour map to draw.
    char_line - str. The line or block character to draw, e.g. █
    n_lines   - int. How many characters to draw.

    Returns
    -------
    line_str - str. A string of length n_lines containing the char_line
               character in a uniform sampling of colours from
               cmap_name.
    """
    try:
        # Matplotlib colourmap:
        cmap = plt.get_cmap(cmap_name)
    except ValueError:
        # CMasher colourmap:
        cmap = plt.get_cmap(f'cmr.{cmap_name}')

    # Get colours:
    colours = cmap(np.linspace(0.0, 1.0, n_lines))
    # Convert tuples to strings:
    colours = (colours * 255).astype(int)
    # Drop the alpha or the colour won't be right!
    colours = ['#%02x%02x%02x' % tuple(c[:-1]) for c in colours]

    line_str = '$'
    for c in colours:
        # s = f"<font color='{c}'>{char_line}</font>"
        s = '\\textcolor{' + f'{c}' + '}{' + f'{char_line}' + '}'
        line_str += s
    line_str += '$'
    return line_str


def select_cmap(cmap_names, key='map1'):
    cmap_displays = [
        make_colourbar_display_string(
            cmap_name, char_line='█', n_lines=15)
        for cmap_name in cmap_names
    ]

    try:
        cmap_name = st.session_state[f'cmap_name_{key}']
    except KeyError:
        cmap_name = cmap_names[0]
    cmap_ind = cmap_names.index(cmap_name)

    cmap_name = st.radio(
        'Colour display for map',
        cmap_names,
        captions=cmap_displays,
        index=cmap_ind,
        key=f'cmap_name_{key}'
    )
    flip = st.checkbox('Reverse colour scale', key=f'flip_{key}')
    if flip:
        cmap_name += '_r'
    if cmap_name.endswith('_r_r'):
        # Remove the double reverse reverse.
        cmap_name = cmap_name[:-4]
    return cmap_name


def select_colour_lims(data_vmin, data_vmax, key='map1'):
    cols = st.columns(2)
    with cols[0]:
        st.write(f'Minimum in the data: {data_vmin}')
        vmin = st.number_input('Minimum', value=data_vmin, key=f'vmin_{key}')
    with cols[1]:
        st.write(f'Maximum in the data: {data_vmax}')
        vmax = st.number_input('Maximum', value=data_vmax, key=f'vmax_{key}')
    return vmin, vmax


def select_histogram_steps(hist_dict, key='map1'):
    cols = st.columns(3)
    with cols[0]:
        vmin = st.number_input('Minimum', value=hist_dict['vmin'],
                               key=f'hist_vmin_{key}')
    with cols[2]:
        vmax = st.number_input('Maximum', value=hist_dict['vmax'],
                               key=f'hist_vmax_{key}')
    with cols[1]:
        step_size = st.number_input('Step size',
                                    value=hist_dict['step_size'],
                                    key=f'hist_step_{key}')
    return vmin, vmax, step_size


def lookup_colour_scale(col, values):
    # For this column of data, use predefined colour bands.
    if 'proportion' in col:
        # Assume data is scaled between 0 and 1.
        colour_scale_dict = {
            'vmin': 10.0,
            'vmax': 90.0,
            'step_size': 10.0,
        }
    else:
        # Show near enough the full range of values.
        # d_min = values.min()
        d_max = values.max()

        # Anchor the min value at zero for now:
        n_edges = 7
        bin_edges = np.linspace(0.0, d_max, n_edges)
        d_step_size = bin_edges[1] - bin_edges[0]
        # Round this step size to something more round:
        # (stackoverflow https://stackoverflow.com/a/3411435)
        step_size = round(d_step_size, -int(floor(log10(abs(d_step_size)))))

        colour_scale_dict = {
            'vmin': step_size,
            'vmax': step_size * (n_edges - 1),
            'step_size': step_size,
        }
    return colour_scale_dict


def select_columns(
        cols_selectable,
        remove_abs_columns_bool=True,
        default_column='',
        **kwargs
        ):
    from utilities.fixed_params import \
        cols_abs, cols_prettier_dict, cols_prettier_reverse_dict
    cols_unit_names = ['stroke_team', 'ssnap_name']
    cols_to_remove = ['polygon_area_km2'] + cols_unit_names
    if remove_abs_columns_bool:
        # Remove columns that are absolute numbers instead of ratios:
        cols_to_remove += cols_abs
    cols_selectable = [c for c in cols_selectable if c not in cols_to_remove]
    # Add the overall population back in:
    cols_selectable += ['population_all']

    # Convert each column name to its prettier version if available:
    cols_selectable = sorted([
        cols_prettier_dict[c] if c in list(cols_prettier_dict.keys()) else c
        for c in cols_selectable
        ])

    # Find where these are in the lists of available columns:
    try:
        default_column = cols_prettier_dict[default_column]
        col1_default_ind = cols_selectable.index(default_column)
    except KeyError:
        # That column isn't in the list.
        col1_default_ind = 0

    # User input:
    col1_pretty = st.selectbox(
        options=cols_selectable,
        index=col1_default_ind,
        **kwargs
        )

    # Pick out the non-pretty column name from the pretty one:
    try:
        col1 = cols_prettier_reverse_dict[col1_pretty]
    except KeyError:
        col1 = col1_pretty
    # Return both versions of the column name:
    return col1, col1_pretty
