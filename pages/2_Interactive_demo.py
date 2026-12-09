"""Streamlit demo for maps of demographics by region.
"""
# ----- Imports -----
import streamlit as st
import pandas as pd
import numpy as np
from traybake import convert

# Custom functions:
from utilities.fixed_params import page_setup
import utilities.container_inputs as inputs
import utilities.plot_maps as plot_maps
from utilities.inputs import load_region_lookup, load_data_columns, load_data_demographics, load_data_units, load_region_outlines, load_grid_df, load_grid_dict, load_grid_bounds
from utilities.plot_scatter import scatter_fields


# ###########################
# ##### START OF SCRIPT #####
# ###########################
page_setup()
st.markdown('# Stroke unit demographics')

container_column_select = st.container()
# Maps:
container_maps = st.empty()
with st.expander('Colour setup'):
    cols = st.columns(2)
    with cols[0]:
        container_map1_cbar_setup = st.container()
    with cols[1]:
        container_map2_cbar_setup = st.container()
# Histogram:
container_hist = st.container()
with st.expander('Histogram setup'):
    cols = st.columns(2)
    with cols[0]:
        container_map1_hist_setup = st.container()
    with cols[1]:
        container_map2_hist_setup = st.container()
# Region selection
with st.sidebar:
    container_region_select = st.container()
    container_region_outline_setup = st.container()
# Statistics tables:
container_scatter = st.container()
container_stats = st.expander('Statistics')
with container_stats:
    container_stats_map1, container_stats_map2 = st.columns(2)

st.markdown('## Full data')
with st.expander('Full data table'):
    container_data_table = st.container()


# --- Select region type ---
df_region_lookup = load_region_lookup()
with container_region_select:
    st.markdown('### Data selection')
    select_label = 'Group data at this level'
    region_display_name, region_collated_name, region_outline_name = (
        inputs.select_region(df_region_lookup, select_label=select_label))

# Which columns are available in this region's demographics data?
cols_selectable = load_data_columns(region_collated_name)
# cols_selectable = list(df_demog.columns)

# --- Select columns to display ---
# Set the default columns.
col1_default = 'imd_weighted_mean'
col2_default = 'ethnic_minority_proportion'

# Select the columns to display:
label1 = 'Data for left map'
label2 = 'Data for right map'
with container_column_select:
    cols = st.columns(2)
with cols[0]:
    col1, col1_pretty = inputs.select_columns(
        cols_selectable, label=label1, default_column=col1_default)
with cols[1]:
    col2, col2_pretty = inputs.select_columns(
        cols_selectable, label=label2, default_column=col2_default)


# --- Import demographic data ---
# Load the stroke unit info:
df_units = load_data_units()
# Load the full demographic data.
# If it's the massive LSOA file, then only load the necessary columns.
cols_to_load = ['LSOA', col1, col2] if region_collated_name == 'LSOA' else None
df_demog = load_data_demographics(region_collated_name, df_units, cols_to_load)

# Display the demographic data:
with container_data_table:
    st.dataframe(df_demog)


# --- Set up colours ---
# cmap_names = ['cosmic_r', 'viridis_r', 'inferno_r', 'neutral_r']
cmap_names = ['iceburn_r', 'seaweed', 'fusion', 'waterlily']
with container_map1_cbar_setup:
    cmap_name_map1 = inputs.select_cmap(cmap_names, key='map1')
with container_map2_cbar_setup:
    cmap_name_map2 = inputs.select_cmap(cmap_names, key='map2')
# Limits of the data:
data_min_map1, data_max_map1 = df_demog[col1].describe().loc[['min', 'max']]
data_min_map2, data_max_map2 = df_demog[col2].describe().loc[['min', 'max']]
# User-chosen limits of the colour scales:
with container_map1_cbar_setup:
    vmin_map1, vmax_map1 = inputs.select_colour_lims(
        data_min_map1, data_max_map1, key=f'{region_collated_name}_map1')
with container_map2_cbar_setup:
    vmin_map2, vmax_map2 = inputs.select_colour_lims(
        data_min_map2, data_max_map2, key=f'{region_collated_name}_map2')
# Create colour scales:
cmap_list1 = plot_maps.make_colour_list(cmap_name_map1, vmin=vmin_map1,
                                        vmax=vmax_map1)
cmap_list2 = plot_maps.make_colour_list(cmap_name_map2, vmin=vmin_map2,
                                        vmax=vmax_map2)


# --- Set up histograms ---
# Pick out the default min, max, and step size for the histograms
# for the selected columns:
col1_histogram_dict = inputs.lookup_colour_scale(col1, df_demog[col1])
col2_histogram_dict = inputs.lookup_colour_scale(col2, df_demog[col2])

with container_map1_hist_setup:
    hist_vmin_map1, hist_vmax_map1, hist_step_size_map1 = (
        inputs.select_histogram_steps(col1_histogram_dict, key='map1'))
with container_map2_hist_setup:
    hist_vmin_map2, hist_vmax_map2, hist_step_size_map2 = (
        inputs.select_histogram_steps(col2_histogram_dict, key='map2'))

# --- Set up region outlines ---
# Have the option to draw some region outlines over the top of the
# main data. Main data regions don't have to match the outline regions.
# Name of the column in the geojson that labels the shapes:
with container_region_outline_setup:
    st.markdown('### Outlines')
    # outline_name = st.selectbox(
    #     'Region outlines to draw on maps',
    #     ['None',
    #      'Ambulance service',
    #      'Closest IVT unit',
    #      'Closest MT unit',
    #      'Closest MT transfer',
    #      'ICB (England) & LHB (Wales)',
    #      'ISDN',
    #      # 'LAD',
    #     ]
    # )

    select_label = 'Region outlines to draw on maps'
    outline_display_name, outline_collated_name, outline_outline_name = (
        inputs.select_region(df_region_lookup, select_label=select_label,
                             ind=0, include_lsoa=False))


# --- Set up geometry for maps ---
# Regions use polygons and LSOA use a heatmap.
if region_collated_name != 'LSOA':
    # Regions.
    map_type = 'boundaries'
    # Load in polygon geometry.
    feature_collection_region = load_region_outlines(region_outline_name)
    # Make a list of the region names present in the geometry...
    list_of_regions = []
    for i, d in enumerate(feature_collection_region['features']):
        region_name = d['properties']['label']
        d['id'] = region_name
        list_of_regions.append(region_name)
    # ... and a matching list of values for those regions.
    list_of_values1 = df_demog.loc[list_of_regions, col1].tolist()
    list_of_values2 = df_demog.loc[list_of_regions, col2].tolist()
else:
    # LSOA.
    map_type = 'heatmap'
    # Load in grid dataframe, dictionary, and bounds in lat/long.
    grid_df = load_grid_df()
    grid_dict = load_grid_dict()
    grid_bounds = load_grid_bounds()
    # Merge the data columns into the grid dataframe.
    grid_df = pd.merge(grid_df, df_demog.reset_index(),
                       left_on='LSOA11NM', right_on='lsoa',
                       how='left')
    # Convert the grid dataframes into one grid per data column.
    # Convert to grid containing this data:
    arr1 = convert.convert_df_to_2darray(
        grid_df, col1, **grid_dict)
    arr2 = convert.convert_df_to_2darray(
        grid_df, col2, **grid_dict)
    # Make a trace of only the heatmap with no background or colour bar
    # and convert it to bytes.
    img1 = plot_maps.make_heatmap_image(arr1, grid_dict, vmin_map1, vmax_map1,
                                        cmap_list1)
    img2 = plot_maps.make_heatmap_image(arr2, grid_dict, vmin_map2, vmax_map2,
                                        cmap_list2)
    # Make a new figure with a map object and overlay the heatmap image.

# Region outlines:
if outline_display_name == 'None':
    # Don't show any outlines.
    feature_collection_outlines = None
    list_of_outlines = None
else:
    # Load in the region outlines geometry.
    feature_collection_outlines = load_region_outlines(outline_outline_name)
    # Make a list of the region names present in the geometry...
    for i, d in enumerate(feature_collection_outlines['features']):
        region_name = d['properties']['label']
        d['id'] = region_name

# --- Draw maps ---
# Setup of background map always the same.
# Use different kwargs to do either polygon choropleth for regions
# or grid heatmap for LSOA.
shared_kwargs = dict(
    map_type=map_type,
    # Colour setup:
    vmin_map1=vmin_map1,
    vmax_map1=vmax_map1,
    vmin_map2=vmin_map2,
    vmax_map2=vmax_map2,
    colorscale1=cmap_list1,
    colorscale2=cmap_list2,
    colorbar_title1=col1_pretty,
    colorbar_title2=col2_pretty,
    # Axis setup:
    title=region_display_name,
    subplot_titles=[col1_pretty, col2_pretty],
    # Region outlines:
    outline_name=outline_display_name,
    fc_outlines=feature_collection_outlines,
    # Stroke units:
    df_units=df_units
)
with container_maps:
    if map_type == 'boundaries':
        # Boundary outlines.
        plot_maps.plot_two_maps(
            fc=feature_collection_region,
            list_of_regions=list_of_regions,
            list_of_values1=list_of_values1,
            list_of_values2=list_of_values2,
            **shared_kwargs
            )
    else:
        # LSOA heatmaps.
        plot_maps.plot_two_maps(
            img1=img1,
            img2=img2,
            grid_bounds=grid_bounds,
            **shared_kwargs
            )


# --- Histograms ---
with container_hist:
    plot_maps.plot_hists(df_demog, col1, col2, hist_vmin_map1, hist_vmax_map1,
                         hist_step_size_map1, col1_pretty, hist_vmin_map2,
                         hist_vmax_map2, hist_step_size_map2, col2_pretty)


# --- Scatter ---
with container_scatter:
    st.markdown('## Relation between two features')
    st.markdown('Compare the variation of two features across regions.')
    if region_collated_name == 'LSOA':
        st.markdown('Not available for LSOA-level data.')
    else:
        cols_selectable = list(df_demog.columns)
        cols_to_remove = [
            'stroke_team', 'ssnap_name', 'closest_ivt_unit',
            'closest_mt_transfer', 'closest_mt_unit'
            ]
        cols_selectable = [c for c in cols_selectable if c not in cols_to_remove]

        cols_scatter_inputs = st.columns(3)
        # Pick features to scatter:
        with cols_scatter_inputs[0]:
            x_feature_name, x_feature_display_name = inputs.select_columns(
                cols_selectable,
                label='Feature for x-axis',
                default_column=col1_default
                )
        with cols_scatter_inputs[1]:
            y_feature_name, y_feature_display_name = inputs.select_columns(
                cols_selectable,
                label='Feature for y-axis',
                default_column=col2_default
                )
        with cols_scatter_inputs[2]:
            c_feature_name, c_feature_display_name = inputs.select_columns(
                [' None'] + cols_selectable,
                label='Feature for colour',
                default_column=''  # defaults to first in list.
                )

        with container_stats:
            cols_scatter_stats = st.columns(3)

        # ----- Statistics -----
        # Find means, std etc.:
        def calculate_stats(vals):
            s = {}
            s['mean'] = vals.mean()
            s['std'] = vals.std()
            s['q1'] = vals.quantile(0.25)
            s['median'] = vals.median()
            s['q3'] = vals.quantile(0.75)

            if int(s['median']) == s['median']:
                s['mean'] = int(round(s['mean'], 0))
                s['std'] = int(round(s['std'], 0))
            return s

        stats_dict_x = calculate_stats(df_demog[x_feature_name])
        stats_dict_y = calculate_stats(df_demog[y_feature_name])

        with cols_scatter_stats[0]:
            st.write(pd.Series(stats_dict_x, name=x_feature_display_name))
        with cols_scatter_stats[1]:
            st.write(pd.Series(stats_dict_y, name=y_feature_display_name))
        with cols_scatter_stats[2]:
            if c_feature_display_name != ' None':
                stats_dict_c = calculate_stats(df_demog[c_feature_name])
                st.write(pd.Series(stats_dict_c, name=c_feature_display_name))

        scatter_fields(
            x_feature_name,
            y_feature_name,
            c_feature_name,
            df_demog,
            [],  # stroke_teams_selected_without_year,
            {},  # team_colours_dict,
            x_feature_display_name,
            y_feature_display_name,
            c_feature_display_name
            )
