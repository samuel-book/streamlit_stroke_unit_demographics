"""
Functions for making plotly maps for Streamlit.
"""
import streamlit as st
import numpy as np
import os
# import geopandas
import base64, io  # for converting heatmap to image

import plotly.graph_objs as go
from plotly.subplots import make_subplots
import plotly.io as pio
# Make sure this is set otherwise images saved from streamlit
# will be black only:
pio.templates.default = 'plotly'
# For image export:
# set explicit headless parameters for chromium (not sure if all are needed)
pio.kaleido.scope.chromium_args = (
    "--headless",
    "--no-sandbox",
    "--single-process",
    "--disable-gpu"
)  # tuple with chromium args
import matplotlib.pyplot as plt  # for get_cmap

from utilities.maps import convert_shapely_polys_into_xy

# from stroke_maps.utils import find_multiindex_column_names
# from stroke_maps.geo import _load_geometry_stroke_units, check_scenario_level
# from stroke_maps.catchment import Catchment
# import stroke_maps.load_data


def create_stroke_team_markers_old(df_units=None):
    """
    Create plotly traces for the stroke team scatter markers.

    Create the traces first and then later actually draw them
    on the figures because some traces need to appear identically
    across multiple subplots.

    Inputs
    ------
    df_units - pd.DataFrame. Information about which units provide
               which services, and this affects which markers are
               drawn for each unit.

    Returns
    -------
    traces - dict. An entry for IVT, MT, and MSU units. Contains
             plotly traces for the markers for the stroke units.
    """

    # Add stroke team markers.
    if df_units is None:
        df_units = stroke_maps.load_data.stroke_unit_region_lookup()
    else:
        pass
    # Build geometry:
    gdf_points_units = stroke_maps.load_data.stroke_unit_coordinates()

    # # # Convert to British National Grid.
    # # The geometry column should be BNG on import, so just overwrite
    # # the longitude and latitude columns that are by default long/lat.
    # col_geo = find_multiindex_column_names(
    #     gdf_points_units, property=['geometry'])
    # # gdf_points_units = gdf_points_units.set_crs(
    # #     'EPSG:27700', allow_override=True)

    # # Overwrite long and lat:
    # gdf_points_units[('Longitude', 'any')] = gdf_points_units[col_geo].x
    # gdf_points_units[('Latitude', 'any')] = gdf_points_units[col_geo].y

    # Set up markers using a new column in DataFrame.
    # Set everything to the IVT marker:
    markers = np.full(len(gdf_points_units), 'circle', dtype=object)
    # Update MT units:
    mask_mt = (gdf_points_units['use_mt'] == 1)
    markers[mask_mt] = 'square'
    # Store in the DataFrame:
    gdf_points_units['marker'] = markers

    # Add markers in separate traces for the sake of legend entries.
    # Pick out which stroke unit types are where in the gdf:
    col_ivt = 'use_ivt'
    col_mt = 'use_mt'
    # col_msu = 'use_msu'
    mask_ivt = gdf_points_units[col_ivt] == 1
    mask_mt = gdf_points_units[col_mt] == 1
    # mask_msu = gdf_points_units[col_msu] == 1

    # Formatting for the markers:
    format_dict = {
        'ivt': {
            'label': 'IVT unit',
            'mask': mask_ivt,
            'marker': 'circle',
            'size': 6,
            'colour': 'white'
        },
        'mt': {
            'label': 'MT unit',
            'mask': mask_mt,
            'marker': 'star',
            'size': 10,
            'colour': 'white'
        },
        # 'msu': {
        #     'label': 'MSU base',
        #     'mask': mask_msu,
        #     'marker': 'square',
        #     'size': 13,
        #     'colour': 'white'
        # },
    }

    # Build the traces for the stroke units...
    traces = {}
    for service, s_dict in format_dict.items():
        mask = s_dict['mask']

        trace = go.Scatter(
            x=gdf_points_units.loc[mask, 'BNG_E'],
            y=gdf_points_units.loc[mask, 'BNG_N'],
            mode='markers',
            marker={
                'symbol': s_dict['marker'],
                'color': s_dict['colour'],
                'line': {'color': 'black', 'width': 1},
                'size': s_dict['size']
            },
            name=s_dict['label'],
            customdata=np.stack(
                [gdf_points_units.loc[mask, 'ssnap_name']],
                axis=-1
                ),
            hovertemplate=(
                '%{customdata[0]}' +
                # Need the following line to remove default "trace" bit
                # in second "extra" box:
                '<extra></extra>'
                )
        )
        traces[service] = trace
    return traces


def plot_stroke_team_markers(fig, df_units, row='all', col='all'):
    # Add markers in separate traces for the sake of legend entries.
    # Pick out which stroke unit types are where in the gdf:
    mask_ivt = (df_units['Use_IVT'] == 1) & (df_units['Use_MT'] == 0)
    mask_mt = df_units['Use_MT'] == 1

    # Formatting for the markers.
    # Marker colours must not be white otherwise they don't show up
    # against a white legend and page background.
    format_dict = {
        'ivt': {
            'label': 'IVT unit',
            'mask': mask_ivt,
            'marker': 'circle',
            'size': 6,
            'colour': 'Gainsboro',
            'scale_factor': 1.5
        },
        'mt': {
            'label': 'MT unit',
            'mask': mask_mt,
            'marker': 'star',
            'size': 10,
            'colour': 'Gainsboro',
            'scale_factor': 1.5
        },
    }

    # Build the traces for the stroke units...
    for service, s_dict in format_dict.items():
        mask = s_dict['mask']

        # Draw each marker twice. Once is the main marker,
        # the other is a slightly larger marker to appear just behind it
        # and act as a border.
        kwargs_list = [
            # Main markers:
            dict(
                marker_size=s_dict['size'],
                marker_color=s_dict['colour'],
                hovertemplate=(
                    '%{customdata[0]}' +
                    # Need the following line to remove default "trace" bit
                    # in second "extra" box:
                    '<extra></extra>'
                ),
                below='housenumber'
            ),
            # Black border around the marker:
            dict(
                marker_size=s_dict['size']*s_dict['scale_factor'],
                marker_color='black',
                hoverinfo='skip',
                below='roadname_major'
            ),
        ]
        # Include allowoverlap to make sure all markers are always
        # drawn, to prevent dynamically removing markers when too
        # closely clustered or only appearing at certain zoom levels.
        for kwargs in kwargs_list:
            fig.add_trace(go.Scattermap(
                lon=df_units.loc[mask, 'long'],
                lat=df_units.loc[mask, 'lat'],
                mode='markers',
                marker_allowoverlap=True,
                marker_symbol=s_dict['marker'],
                name=s_dict['label'],
                customdata=np.stack(
                    [df_units.loc[mask, 'SSNAP name']],
                    axis=-1
                    ),
                **kwargs
            ), row=row, col=col)


def plotly_blank_maps(subplot_titles: list = None, n_blank: int = 2):
    """
    Create dummy subplots with blank maps in them to mask load times.

    Inputs
    ------
    subplot_titles - list or None. Titles for the subplots.
    n_blank        - int. How many subplots to create.
    """
    path_to_file = os.path.join('data', 'outline_england_wales.geojson')
    gdf_ew = geopandas.read_file(path_to_file)
    gdf_ew = gdf_ew.to_crs('EPSG:27700')

    x_list, y_list = convert_shapely_polys_into_xy(gdf_ew)
    gdf_ew['x'] = x_list
    gdf_ew['y'] = y_list

    # ----- Plotting -----
    fig = make_subplots(
        rows=1, cols=n_blank,
        horizontal_spacing=0.0,
        subplot_titles=subplot_titles
        )

    # Add each row of the dataframe separately.
    # Scatter the edges of the polygons and use "fill" to colour
    # within the lines.
    for i in gdf_ew.index:
        fig.add_trace(go.Scatter(
            x=gdf_ew.loc[i, 'x'],
            y=gdf_ew.loc[i, 'y'],
            mode='lines',
            fill="toself",
            fillcolor='rgba(0, 0, 0, 0)',
            line_color='grey',
            showlegend=False,
            hoverinfo='skip',
            ), row='all', col='all'
            )

    # Add a blank trace to create space for a legend.
    # Stupid? Yes. Works? Also yes.
    fig.add_trace(go.Scatter(
        x=[None],
        y=[None],
        mode='markers',
        marker={'color': 'rgba(0,0,0,0)'},
        name=' ' * 20
    ))

    # Equivalent to pyplot set_aspect='equal':
    fig.update_yaxes(col=1, scaleanchor='x', scaleratio=1)
    fig.update_yaxes(col=2, scaleanchor='x2', scaleratio=1)

    # Shared pan and zoom settings:
    fig.update_xaxes(matches='x')
    fig.update_yaxes(matches='y')

    # Remove axis ticks:
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False)
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False)

    # Figure setup.
    fig.update_layout(
        # width=1200,
        height=700,
        margin_t=40,
        margin_b=60  # mimic space taken up by colourbar
        )

    # Disable clicking legend to remove trace:
    fig.update_layout(legend_itemclick=False)
    fig.update_layout(legend_itemdoubleclick=False)

    # Options for the mode bar.
    # (which doesn't appear on touch devices.)
    plotly_config = {
        # Mode bar always visible:
        # 'displayModeBar': True,
        # Plotly logo in the mode bar:
        'displaylogo': False,
        # Remove the following from the mode bar:
        'modeBarButtonsToRemove': [
            # 'zoom',
            # 'pan',
            'select',
            # 'zoomIn',
            # 'zoomOut',
            'autoScale',
            'lasso2d'
            ],
        # Options when the image is saved:
        'toImageButtonOptions': {'height': None, 'width': None},
        }

    # Write to streamlit:
    st.plotly_chart(fig, use_container_width=True, config=plotly_config)


def plotly_many_maps(
        gdf_lhs: geopandas.GeoDataFrame,
        gdf_rhs: geopandas.GeoDataFrame,
        gdf_catchment_lhs: geopandas.GeoDataFrame = None,
        gdf_catchment_rhs: geopandas.GeoDataFrame = None,
        outline_names_col: str = '',
        outline_name: str = '',
        traces_units: dict = None,
        unit_subplot_dict: dict = {},
        subplot_titles: list = [],
        legend_title: str = '',
        colour_dict: dict = {},
        colour_diff_dict: dict = {},
        use_discrete_cmap: bool = True
        ):
    """
    Main map-drawing function.

    Inputs
    ------
    gdf_lhs           - geopandas.GeoDataFrame. Data for left-hand
                        side.
    gdf_rhs           - geopandas.GeoDataFrame. Data for right-hand
                        side.
    gdf_catchment_lhs - geopandas.GeoDataFrame. Optional. Data to
                        plot over the top of the other gdf, for example
                        catchment area outlines. For left-hand map.
    gdf_catchment_rhs - geopandas.GeoDataFrame. Optional. Same but for
                        right-hand map.
    outline_names_col - str. Name of the column in gdf_catchment that
                        contains data to show on the hover text.
    outline_name      - str. One value from the 'outcome_type' column
                        in gdf_catchment. (Should all be same values).
    traces_units      - dict. Plotly traces of scatter markers for
                        stroke units.
    unit_subplot_dict - dict. Which unit traces should be shown on
                        which subplots (by number).
    subplot_titles    - list. Title appearing above each subplot.
    legend_title      - str. Title for the legend.
    colour_dict       - dict. Colour band labels to hex colour lookup
                        for the left-hand-side map.
    colour_diff_dict  - dict. Same for the right-hand-side map.
    """
    # ----- Plotting -----
    fig = make_subplots(
        rows=1, cols=2,
        horizontal_spacing=0.0,
        # subplot_titles=subplot_titles
        )

    # Add a blank outline of England:
    path_to_file = os.path.join('data', 'outline_england_wales.geojson')
    gdf_ew = geopandas.read_file(path_to_file)
    gdf_ew = gdf_ew.to_crs('EPSG:27700')

    x_list, y_list = convert_shapely_polys_into_xy(gdf_ew)
    gdf_ew['x'] = x_list
    gdf_ew['y'] = y_list

    # Add each row of the dataframe separately.
    # Scatter the edges of the polygons and use "fill" to colour
    # within the lines.
    for i in gdf_ew.index:
        fig.add_trace(go.Scatter(
            x=gdf_ew.loc[i, 'x'],
            y=gdf_ew.loc[i, 'y'],
            mode='lines',
            fill="toself",
            fillcolor='rgba(0, 0, 0, 0)',
            line_color='grey',
            showlegend=False,
            hoverinfo='skip',
            ), row='all', col='all'
            )

    # Return a gdf of some x, y coordinates to scatter
    # in such a tiny size that they'll never be seen,
    # but that will cause the colourbar of the colour scale to display.
    # Separate colour scales for the two maps.

    def draw_dummy_scatter(fig, colour_dict, col=1, trace_name='', use_discrete=True):
        # Dummy coordinates:
        # Isle of Man: 238844, 482858
        bonus_x = 238844
        bonus_y = 482858
        x_dummy = np.array([bonus_x]*2)
        y_dummy = np.array([bonus_y]*2)
        z_dummy = np.array([0.0, 1.0])

        # Sometimes the ticks don't show at the very ends of the colour bars.
        # In that case, cheat with e.g.
        # tick_locs = [bounds[0] + 1e-2, *bounds[1:-1], bounds[-1] - 1e-3]
        tick_locs = colour_dict['bounds_for_colour_scale']

        tick_names = [f'{t:.3f}' for t in colour_dict['v_bands']]
        if use_discrete:
            tick_names = ['←', *tick_names, '→']
        else:
            # Budge along the first tick a bit so it isn't cut off.
            tick_locs[0] += (tick_locs[1] - tick_locs[0]) * 0.2

        # Replace zeroish with zero:
        # (this is a visual difference only - it combines two near-zero
        # ticks and their labels into a single tick.)
        if colour_dict['diverging']:
            ind_z = np.where(np.sign(colour_dict['v_bands']) >= 0.0)[0][0] + 1
            tick_z = np.mean([tick_locs[ind_z-1], tick_locs[ind_z]])
            name_z = '0'

            tick_locs_z = np.append(tick_locs[:ind_z - 1], tick_z)
            tick_locs_z = np.append(tick_locs_z, tick_locs[ind_z+1:])
            tick_locs = tick_locs_z

            tick_names_z = np.append(tick_names[:ind_z - 1], name_z)
            tick_names_z = np.append(tick_names_z, tick_names[ind_z+1:])
            tick_names = tick_names_z

        # Add dummy scatter:
        fig.add_trace(go.Scatter(
            x=x_dummy,
            y=y_dummy,
            marker=dict(
                color=z_dummy,
                colorscale=colour_dict['colour_scale'],
                colorbar=dict(
                    thickness=20,
                    tickmode='array',
                    tickvals=tick_locs,
                    ticktext=tick_names,
                    # ticklabelposition='outside top'
                    title=colour_dict['title']
                    ),
                size=1e-4,
                ),
            showlegend=False,
            mode='markers',
            hoverinfo='skip',
            name=trace_name
        ), row='all', col=col)

        return fig

    fig = draw_dummy_scatter(fig, colour_dict, col=1, trace_name='cbar', use_discrete=use_discrete_cmap)
    fig = draw_dummy_scatter(fig, colour_diff_dict, col=2,
                             trace_name='cbar_diff', use_discrete=use_discrete_cmap)
    fig.update_traces(
        {'marker': {'colorbar': {
            'orientation': 'h',
            'x': 0.0,
            'y': -0.1,
            'len': 0.5,
            'xanchor': 'left',
            'title_side': 'bottom'
            # 'xref': 'paper'
            }}},
        selector={'name': 'cbar'}
        )
    fig.update_traces(
        {'marker': {'colorbar': {
            'orientation': 'h',
            'x': 1.0,
            'y': -0.1,
            'len': 0.5,
            'xanchor': 'right',
            'title_side': 'bottom'
            # 'xref': 'paper'
            }}},
        selector={'name': 'cbar_diff'}
        )

    # Add each row of the dataframe separately.
    # Scatter the edges of the polygons and use "fill" to colour
    # within the lines.
    # I can't get hoverlabels working for the life of me so
    # use 'text' param instead.
    show_hoverinfo = 'skip' if use_discrete_cmap else None
    name_col = 'colour_str' if use_discrete_cmap else gdf_lhs.columns[0]

    for i in gdf_lhs.index:
        try:
            val = gdf_lhs.at[i, 'outcome']
        except KeyError:
            # 'outcome' column doesn't exist
            val = ''

        fig.add_trace(go.Scatter(
            x=gdf_lhs.loc[i, 'x'],
            y=gdf_lhs.loc[i, 'y'],
            mode='lines',
            fill="toself",
            fillcolor=gdf_lhs.loc[i, 'colour'],
            line_width=0,
            text=f'{val}',
            hoverinfo=show_hoverinfo,
            name=gdf_lhs.loc[i, name_col],
            showlegend=False,
            ), row='all', col=1
            )

    for i in gdf_rhs.index:
        try:
            val = gdf_rhs.at[i, 'outcome']
        except KeyError:
            # 'outcome' column doesn't exist
            val = ''
        fig.add_trace(go.Scatter(
            x=gdf_rhs.loc[i, 'x'],
            y=gdf_rhs.loc[i, 'y'],
            mode='lines',
            fill="toself",
            fillcolor=gdf_rhs.loc[i, 'colour'],
            line_width=0,
            text=f'{val}',
            hoverinfo=show_hoverinfo,
            name=gdf_rhs.loc[i, name_col],
            showlegend=False
            ), row='all', col=2
            )

    def draw_outline(fig, gdf_catchment, col='all'):
        # I can't for the life of me get hovertemplate working here
        # for mysterious reasons, so just stick to "text" for hover info.
        for i in gdf_catchment.index:
            fig.add_trace(go.Scatter(
                x=gdf_catchment.loc[i, 'x'],
                y=gdf_catchment.loc[i, 'y'],
                mode='lines',
                fill="toself",
                fillcolor=gdf_catchment.loc[i, 'colour'],
                line_color='grey',
                name=gdf_catchment.loc[i, 'outline_type'],
                text=gdf_catchment.loc[i, outline_names_col],
                hoverinfo="text",
                hoverlabel=dict(bgcolor='red'),
                ), row='all', col=col
                )

    if gdf_catchment_lhs is None:
        pass
    else:
        draw_outline(fig, gdf_catchment_lhs, col=1)

    if gdf_catchment_rhs is None:
        pass
    else:
        draw_outline(fig, gdf_catchment_rhs, col=2)

    fig.update_traces(
        hoverlabel=dict(
            bgcolor='grey',
            font_color='white'),
        selector={'name': outline_name}
    )
    # Equivalent to pyplot set_aspect='equal':
    fig.update_yaxes(col=1, scaleanchor='x', scaleratio=1)
    fig.update_yaxes(col=2, scaleanchor='x2', scaleratio=1)

    # Shared pan and zoom settings:
    fig.update_xaxes(matches='x')
    fig.update_yaxes(matches='y')

    # Remove axis ticks:
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False)
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False)

    # --- Stroke unit scatter markers ---
    if len(unit_subplot_dict) > 0:
        if gdf_catchment_lhs is None:
            pass
        else:
            # # Add a blank trace to put a gap in the legend.
            # Stupid? Yes. Works? Also yes.
            # Make sure the name isn't the same as any other blank name
            # already set, e.g. in combo_colour_dict.
            fig.add_trace(go.Scatter(
                x=[None],
                y=[None],
                marker={'color': 'rgba(0,0,0,0)'},
                name=' ' * 10
            ))

        # Create the scatter traces for the stroke units in advance
        # and then add traces to the subplots.
        for service, grid_lists in unit_subplot_dict.items():
            for grid_list in grid_lists:
                row = grid_list[0]
                col = grid_list[1]
                fig.add_trace(traces_units[service], row=row, col=col)

    # Remove repeat legend names:
    # (e.g. multiple sets of IVT unit, MT unit)
    # from https://stackoverflow.com/a/62162555
    names = set()
    fig.for_each_trace(
        lambda trace:
            trace.update(showlegend=False)
            if (trace.name in names) else names.add(trace.name))
    # This makes sure that if multiple maps use the exact same
    # colours and labels, the labels only appear once in the legend.

    fig.update_layout(
        legend=dict(
            title_text=legend_title,
            bordercolor='grey',
            borderwidth=2
        )
    )

    # Figure setup.
    fig.update_layout(
        # width=1200,
        height=700,
        margin_t=40,
        margin_b=0
        )

    # Disable clicking legend to remove trace:
    fig.update_layout(legend_itemclick=False)
    fig.update_layout(legend_itemdoubleclick=False)

    # Options for the mode bar.
    # (which doesn't appear on touch devices.)
    plotly_config = {
        # Mode bar always visible:
        # 'displayModeBar': True,
        # Plotly logo in the mode bar:
        'displaylogo': False,
        # Remove the following from the mode bar:
        'modeBarButtonsToRemove': [
            # 'zoom',
            # 'pan',
            'select',
            # 'zoomIn',
            # 'zoomOut',
            'autoScale',
            'lasso2d'
            ],
        # Options when the image is saved:
        'toImageButtonOptions': {'height': None, 'width': None},
        }

    # Write to streamlit:
    st.plotly_chart(
        fig,
        use_container_width=True,
        config=plotly_config
        )


def plot_two_maps(
        map_type='boundaries',
        img1=None,
        img2=None,
        grid_bounds=None,
        fc=None,
        list_of_regions=None,
        list_of_values1=None,
        list_of_values2=None,
        vmin_map1=None,
        vmax_map1=None,
        vmin_map2=None,
        vmax_map2=None,
        title=None,
        colorbar_title1=None,
        colorbar_title2=None,
        subplot_titles=None,
        outline_name='None',
        fc_outlines=None,
        colorscale1=None,
        colorscale2=None,
        df_units=None,
        ):
    """

    Note as of December 2026, no shared zoom setting available for
    map subplots. See https://community.plotly.com/t/mapbox-subplots-matching-axes/47525
    """
    fig = make_subplots(
        rows=1, cols=2,
        horizontal_spacing=0.0,
        shared_xaxes=True, shared_yaxes=True,
        subplot_titles=subplot_titles,
        specs=[[{'type': 'map'}, {'type': 'map'}]],
        )

    # Set up colour bar locations:
    colorbar_dict = {'orientation': 'h', 'x': 0.0, 'y': -0.18, 'len': 0.5,
                     'xanchor': 'left', 'title_side': 'bottom',
                     'title': colorbar_title1}
    colorbar_dict2 = {'orientation': 'h', 'x': 1.0, 'y': -0.18, 'len': 0.5,
                      'xanchor': 'right', 'title_side': 'bottom',
                      'title': colorbar_title2}

    if map_type == 'boundaries':
        plot_boundaries(fig, fc, list_of_regions, list_of_values1,
                        vmin_map1, vmax_map1, colorbar_dict, colorscale1,
                        col=1)
        plot_boundaries(fig, fc, list_of_regions, list_of_values2,
                        vmin_map2, vmax_map2, colorbar_dict2,
                        colorscale2, col=2)
    else:
        # Empty background map:
        fig.add_trace(go.Scattermap(), col=1, row=1)
        fig.add_trace(go.Scattermap(), col=2, row=1)
        # # LSOA data:
        plot_heatmap(fig, img1, grid_bounds, vmin_map1, vmax_map1,
                     colorbar_dict, colorscale1, col=1, row=1)
        plot_heatmap(fig, img2, grid_bounds, vmin_map2, vmax_map2,
                     colorbar_dict2, colorscale2, col=2, row=1)

    if outline_name == 'None':
        pass
    else:
        plot_outlines(fig, fc_outlines, row='all', col='all')

    # Update zoom settings:
    style = 'streets'
    bounds_dict = {"west": -10, "east": 5, "south": 49, "north": 57}
    cent = {"lat": 55, "lon": -2}
    fig.update_layout(map_style=style, map2_style=style,
                      map_center=cent, map2_center=cent,
                      map_bounds=bounds_dict, map2_bounds=bounds_dict)

    # Stroke units:
    plot_stroke_team_markers(fig, df_units)
    # Remove repeat legend names:
    # (e.g. multiple sets of IVT unit, MT unit)
    # from https://stackoverflow.com/a/62162555
    names = set()
    fig.for_each_trace(
        lambda trace:
            trace.update(showlegend=False)
            if (trace.name in names) else names.add(trace.name))
    # This makes sure that if multiple maps use the exact same
    # colours and labels, the labels only appear once in the legend.

    fig.update_layout(
        title_text=title,
        height=700, margin_t=60, margin_b=0,
        # Disable clicking legend to remove trace:
        legend_itemclick=False, legend_itemdoubleclick=False
        )

    plotly_config = get_plotly_config()

    # Write to streamlit:
    st.plotly_chart(
        fig,
        use_container_width=True,
        config=plotly_config
        )


def plot_boundaries(
        fig,
        fc,
        region_names,
        region_values,
        vmin,
        vmax,
        d=None,
        colorscale=None,
        row='all',
        col='all',
        ):
    # Overlay outlines:
    fig.add_trace(go.Choroplethmap(
        geojson=fc,
        locations=region_names,
        z=region_values,
        zmin=vmin,
        zmax=vmax,
        below='road_trunk_case_noramp',
        colorbar=d,
        colorscale=colorscale
    ), row=row, col=col)


def plot_outlines(
        fig,
        fc,
        row='all',
        col='all',
        ):
    # Overlay outlines:
    fillcolour = '#00000000'
    for i, feat in enumerate(fc['features']):
        region = feat['properties']['label']
        fig.add_trace(go.Choroplethmap(
            geojson=feat,
            locations=[region],
            colorscale=[[0, fillcolour], [1, fillcolour]],
            marker_line_color='black',
            marker_line_width=2.0,
            z=[1],  # junk data
            showscale=False,  # don't show colour bar
            name=region,
            hoverinfo='skip',
            below='watername_ocean',
        ), row=row, col=col)


def make_heatmap_image(arr_values, transform_dict, vmin=None, vmax=None,
                       colorscale=None):
    fig = go.Figure()

    # Draw the grid image:
    fig.add_trace(go.Heatmap(
        z=arr_values,
        transpose=False,
        x0=transform_dict['xmin'],
        dx=transform_dict['cell_width'],
        y0=transform_dict['ymin'],
        dy=transform_dict['cell_height'],
        zmin=vmin,
        zmax=vmax,
        showscale=False,
        colorscale=colorscale,
        # hoverinfo='skip',
    ))
    fig.update_layout(
        width=transform_dict['n_cols'],
        height=transform_dict['n_rows'],
        xaxis_showticklabels=False,
        yaxis_showticklabels=False,
        margin=dict(t=0, r=0, b=0, l=0),  # Very important to set margins=0!!!!
        # Set background to transparent:
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
    )
    # Remove background gridlines:
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False)
    # Convert this plotly figure into an image:
    # Upscale the image resolution to prevent blurriness on reload.
    b = io.BytesIO(fig.to_image(format="png", scale=3))
    b64 = base64.b64encode(b.getvalue())
    imgsource = "data:image/png;base64," + b64.decode("utf-8")
    # Don't show the fig.
    return imgsource


def plot_heatmap(
        fig,
        img,
        grid_bounds,
        vmin,
        vmax,
        colorbar_dict=None,
        colorscale=None,
        col=None,
        row=None,
        ):
    # Setup for adding the heatmap image:
    image_bounds_latlong = [
        [grid_bounds[0], grid_bounds[3]],  # xmin, ymax
        [grid_bounds[2], grid_bounds[3]],  # xmax, ymax
        [grid_bounds[2], grid_bounds[1]],  # xmax, ymin
        [grid_bounds[0], grid_bounds[1]],  # xmin, ymin
    ]
    # Add the heatmap image:
    d = dict(
        below='road_trunk_case_noramp',
        source=img,
        sourcetype="image",
        coordinates=image_bounds_latlong
    )
    if col == 1:
        fig.update_layout(
            map_layers=[d],
            # map_domain={'column': col, 'row': row}
        )
    else:
        fig.update_layout(
            map2_layers=[d],
            # map_domain={'column': col, 'row': row}
        )

    # Add a fake trace to get a colour bar:
    gj_dummy = {"geometry": {"coordinates": [], "type": "Polygon"},
                "id": "Dummy", "properties": {"label": "Dummy"},
                "type": "Feature"}
    fig.add_trace(go.Choroplethmap(
        geojson=gj_dummy,
        locations=['Dummy'],
        z=[0],
        zmin=vmin,
        zmax=vmax,
        hoverinfo='skip',
        colorbar=colorbar_dict,
        colorscale=colorscale
    ), col=col, row=row)


def get_plotly_config():
    # Options for the mode bar.
    # (which doesn't appear on touch devices.)
    plotly_config = {
        # Mode bar always visible:
        # 'displayModeBar': True,
        # Plotly logo in the mode bar:
        'displaylogo': False,
        # Remove the following from the mode bar:
        'modeBarButtonsToRemove': [
            # 'zoom',
            # 'pan',
            'select',
            # 'zoomIn',
            # 'zoomOut',
            'autoScale',
            'lasso2d'
            ],
        # Options when the image is saved:
        'toImageButtonOptions': {'height': None, 'width': None},
        }
    return plotly_config


def make_colour_list(
        cmap_name: str = 'viridis',
        n_colours: int = 101,
        remove_white: bool = False,
        vmax: float = 1.0,
        vmin: float = -1.0
        ):
    """
    Pick out a list of rgba strings from part of a colour map.

    The sanity checks here work best for diverging colour maps.
    This function checks the relative values of vmin and vmax to
    check whether to use: the full cmap; only the left side or only
    the right side; or a portion of the cmap where the central value
    of the full cmap is not the central value of the portion.
    e.g. full cmap: █▓▒░░▒▓█, portion ▒░░▒▓██

    Inputs
    ------
    cmap_name    - str. Name of colour map to sample. Can use any
                   pyplot or cmasher name. Diverging cmaps work best.
    n_colours    - int. How many colours to sample.
    remove_white - bool. Whether to remove pure white colour from
                   resulting list. Had some unexpected plotly
                   behaviour with white while testing.
    vmax         - float. Maximum value in the plotting range.
    vmin         - float. Minimum value in the plotting range.

    Returns
    -------
    colour_list - list. List of rgba() colour strings from the sampled
                  portion of the cmap for cmap_name.
    """
    # Get colour values:
    try:
        # Matplotlib colourmap:
        cmap = plt.get_cmap(cmap_name)
    except ValueError:
        # CMasher colourmap:
        cmap = plt.get_cmap(f'cmr.{cmap_name}')

    # Work out which part of the colour map to sample.
    # If vmax is +ve and vmin is -ve, use both halves of the diverging
    # colourmap. If both are +ve, use only the top half.
    if vmin == -vmax:
        # █▓▒░░▒▓█ Sample the full diverging colourmap.
        bmin = 0.0
        bmax = 1.0
    elif np.sign(vmin) == -np.sign(vmax):
        # vmin is -ve, vmax is +ve, but zero is not halfway.
        if np.abs(vmax) > np.abs(vmin):
            # ▒░░▒▓██ Use the full right-hand-side of the cmap
            # and part of the left-hand-side.
            bmax = 1.0
            bmin = 0.5 * (1.0 - (np.abs(vmin) / np.abs(vmax)))
        else:
            # ██▓▒░░▒ Use the full left-hand-side of the cmap
            # and part of the right-hand-side.
            bmin = 0.0
            bmax = 0.5 * (1.0 + (np.abs(vmax) / np.abs(vmin)))
    elif np.sign(vmax) == 0:
        # ██▓▓▒▒░░ Max value is zero. Use only left-hand-side of cmap.
        bmin = 0.0
        bmax = 0.5
    elif np.sign(vmin) == 0:
        # ░░▒▒▓▓██ Min value is zero. Use only right-hand-side of cmap.
        bmin = 0.5
        bmax = 1.0
    elif np.sign(vmax) == -1:
        # ██▓▓▒▒░░ Both vmin and vmax are -ve.
        # Use the left half of the cmap:
        bmin = 0.0
        bmax = 0.5
    elif np.sign(vmax) == 1:
        # ░░▒▒▓▓██ Both vmin and vmax are +ve.
        # Use the right half of the cmap:
        bmin = 0.5
        bmax = 1.0
    else:
        # This shouldn't happen. Use the full cmap.
        bmin = 0.0
        bmax = 1.0

    cbands = np.linspace(bmin, bmax, n_colours)
    colour_list = cmap(cbands)
    # # Convert tuples to strings:
    # Use format_float_positional to stop tiny floats being printed
    # with scientific notation.
    colour_list = np.array([
        'rgba(' +
        # ','.join([f'{np.format_float_positional(c1, precision=100)}'
        ', '.join([f'{int(np.round(c1 * 255, 0))}'
                  for c1 in c]) +
        ')' for c in colour_list
        ])

    if remove_white:
        # Plotly doesn't seem to handle white well so remove it:
        colour_list = [c for c in colour_list if c != 'rgba(1.,1.,1.,1.)']

    return colour_list


def plot_hists_old(
        df_demog, col1, col2,
        colour_dict_map1, colour_dict_map2,
        subplot_titles=['', ''],
        use_discrete_cmap=True
        ):
    # Get variables out of the dictionaries:
    vmin_map1 = colour_dict_map1['v_min']
    step_size_map1 = colour_dict_map1['step_size']
    vmax_map1 = colour_dict_map1['v_max']
    vmin_map2 = colour_dict_map2['v_min']
    step_size_map2 = colour_dict_map2['step_size']
    vmax_map2 = colour_dict_map2['v_max']

    bin_colours_map1 = list(colour_dict_map1['colour_map'].values())
    bin_colours_map2 = list(colour_dict_map2['colour_map'].values())
    if use_discrete_cmap:
        pass
    else:
        # bin_colours_map1 = (
        #     [bin_colours_map1[0]] + bin_colours_map1 + [bin_colours_map1[-1]])
        # bin_colours_map2 = (
        #     [bin_colours_map2[0]] + bin_colours_map2 + [bin_colours_map2[-1]])
        # Overwrite - use same colour for all bins.
        bin_colours_map1 = ['grey'] * (len(bin_colours_map1) + 2)
        bin_colours_map2 = ['grey'] * (len(bin_colours_map2) + 2)

    # Calculate bin sizes:
    hist_map1, bins_map1 = np.histogram(
        df_demog[col1],
        bins=np.arange(vmin_map1, vmax_map1+step_size_map1, step_size_map1)
        )
    hist_map2, bins_map2 = np.histogram(
        df_demog[col2],
        bins=np.arange(vmin_map2, vmax_map2+step_size_map2, step_size_map2)
        )

    # How many regions are below the first bin (under)
    # and above the last bin (over)?
    n_under_map1 = len(np.where(df_demog[col1] < vmin_map1)[0])
    n_over_map1 = len(np.where(df_demog[col1] > vmax_map1)[0])
    n_under_map2 = len(np.where(df_demog[col2] < vmin_map2)[0])
    n_over_map2 = len(np.where(df_demog[col2] > vmax_map2)[0])

    fig = make_subplots(
        rows=1, cols=2,
        # horizontal_spacing=0.0,
        # subplot_titles=subplot_titles
        )

    for i in range(len(hist_map1)):
        fig.add_trace(go.Bar(
            x=[bins_map1[i] + 0.5*step_size_map1],
            y=[hist_map1[i]],
            name=col1,
            width=step_size_map1,
            marker=dict(color=bin_colours_map1[i+1],
                        line=dict(color='silver', width=1)),
            showlegend=False,
            hoverinfo='y'
        ), row=1, col=1)

    for i in range(len(hist_map2)):
        fig.add_trace(go.Bar(
            x=[bins_map2[i] + 0.5*step_size_map2],
            y=[hist_map2[i]],
            name=col2,
            width=step_size_map2,
            marker=dict(color=bin_colours_map2[i+1],
                        line=dict(color='silver', width=1)),
            showlegend=False,
            hoverinfo='y'
        ), row=1, col=2)

    # Add space either side to match the colourbar above:
    fig.update_layout(xaxis_range=[
        vmin_map1 - step_size_map1, vmax_map1 + step_size_map1
        ])
    fig.update_layout(xaxis2_range=[
        vmin_map2 - step_size_map2, vmax_map2 + step_size_map2
        ])

    # Add annotations in the space.
    fig.add_annotation(
        x=np.mean([vmin_map1, vmin_map1 - step_size_map1]),
        y=0.0,
        text=f'+{n_under_map1}<br>regions',
        yshift=10,
        showarrow=False,
        bordercolor=bin_colours_map1[0],
        row=1, col=1
        )
    fig.add_annotation(
        x=np.mean([vmax_map1, vmax_map1 + step_size_map1]),
        y=0.0,
        text=f'+{n_over_map1}<br>regions',
        yshift=10,
        showarrow=False,
        bordercolor=bin_colours_map1[-1],
        row=1, col=1
        )
    fig.add_annotation(
        x=np.mean([vmin_map2, vmin_map2 - step_size_map2]),
        y=0.0,
        text=f'+{n_under_map2}<br>regions',
        yshift=10,
        showarrow=False,
        bordercolor=bin_colours_map2[0],
        row=1, col=2
        )
    fig.add_annotation(
        x=np.mean([vmax_map2, vmax_map2 + step_size_map2]),
        y=0.0,
        text=f'+{n_over_map2}<br>regions',
        yshift=10,
        showarrow=False,
        bordercolor=bin_colours_map2[-1],
        row=1, col=2
        )

    # Figure setup.
    fig.update_layout(
        # width=1200,
        height=300,
        margin_t=40,
        margin_b=0
        )
    # Axis labels:
    fig.update_layout(xaxis_title=subplot_titles[0])
    fig.update_layout(yaxis_title='Number of regions')
    fig.update_layout(xaxis2_title=subplot_titles[1])
    fig.update_layout(yaxis2_title='Number of regions')
    # Axis ticks to match colourbar ticks:
    fig.update_layout(xaxis=dict(
        tickmode='array',
        tickvals=[vmin_map1 - step_size_map1, *list(bins_map1),
                  vmax_map1 + step_size_map1]
        ))
    fig.update_layout(xaxis2=dict(
        tickmode='array',
        tickvals=[vmin_map2 - step_size_map2, *list(bins_map2),
                  vmax_map2 + step_size_map2]
        ))
    # Disable clicking legend to remove trace:
    fig.update_layout(legend_itemclick=False)
    fig.update_layout(legend_itemdoubleclick=False)

    # Options for the mode bar.
    # (which doesn't appear on touch devices.)
    plotly_config = {
        # Mode bar always visible:
        # 'displayModeBar': True,
        # Plotly logo in the mode bar:
        'displaylogo': False,
        # Remove the following from the mode bar:
        'modeBarButtonsToRemove': [
            # 'zoom',
            # 'pan',
            'select',
            # 'zoomIn',
            # 'zoomOut',
            'autoScale',
            'lasso2d'
            ],
        # Options when the image is saved:
        'toImageButtonOptions': {'height': None, 'width': None},
        }

    # Write to streamlit:
    st.plotly_chart(
        fig,
        use_container_width=True,
        config=plotly_config
        )


def plot_hists(
        df_demog, col1, col2, vmin_map1, vmax_map1,
        step_size_map1, col1_pretty, vmin_map2,
        vmax_map2, step_size_map2, col2_pretty
        ):
    # Calculate bin sizes:
    hist_map1, bins_map1 = np.histogram(
        df_demog[col1],
        bins=np.arange(vmin_map1, vmax_map1+step_size_map1, step_size_map1)
        )
    hist_map2, bins_map2 = np.histogram(
        df_demog[col2],
        bins=np.arange(vmin_map2, vmax_map2+step_size_map2, step_size_map2)
        )

    # How many regions are below the first bin (under)
    # and above the last bin (over)?
    n_under_map1 = len(np.where(df_demog[col1] < vmin_map1)[0])
    n_over_map1 = len(np.where(df_demog[col1] > vmax_map1)[0])
    n_under_map2 = len(np.where(df_demog[col2] < vmin_map2)[0])
    n_over_map2 = len(np.where(df_demog[col2] > vmax_map2)[0])

    fig = make_subplots(
        rows=1, cols=2,
        # horizontal_spacing=0.0,
        # subplot_titles=subplot_titles
        )

    for i in range(len(hist_map1)):
        fig.add_trace(go.Bar(
            x=[bins_map1[i] + 0.5*step_size_map1],
            y=[hist_map1[i]],
            name=col1,
            width=step_size_map1,
            marker=dict(color='grey',
                        line=dict(color='silver', width=1)),
            showlegend=False,
            hoverinfo='y'
        ), row=1, col=1)

    for i in range(len(hist_map2)):
        fig.add_trace(go.Bar(
            x=[bins_map2[i] + 0.5*step_size_map2],
            y=[hist_map2[i]],
            name=col2,
            width=step_size_map2,
            marker=dict(color='grey',
                        line=dict(color='silver', width=1)),
            showlegend=False,
            hoverinfo='y'
        ), row=1, col=2)

    # Add space either side to match the colourbar above:
    fig.update_layout(xaxis_range=[
        vmin_map1 - step_size_map1, vmax_map1 + step_size_map1
        ])
    fig.update_layout(xaxis2_range=[
        vmin_map2 - step_size_map2, vmax_map2 + step_size_map2
        ])

    # Add annotations in the space.
    fig.add_annotation(
        x=np.mean([vmin_map1, vmin_map1 - step_size_map1]),
        y=0.0,
        text=f'+{n_under_map1}<br>regions',
        yshift=10,
        showarrow=False,
        bordercolor='grey',
        row=1, col=1
        )
    fig.add_annotation(
        x=np.mean([vmax_map1, vmax_map1 + step_size_map1]),
        y=0.0,
        text=f'+{n_over_map1}<br>regions',
        yshift=10,
        showarrow=False,
        bordercolor='grey',
        row=1, col=1
        )
    fig.add_annotation(
        x=np.mean([vmin_map2, vmin_map2 - step_size_map2]),
        y=0.0,
        text=f'+{n_under_map2}<br>regions',
        yshift=10,
        showarrow=False,
        bordercolor='grey',
        row=1, col=2
        )
    fig.add_annotation(
        x=np.mean([vmax_map2, vmax_map2 + step_size_map2]),
        y=0.0,
        text=f'+{n_over_map2}<br>regions',
        yshift=10,
        showarrow=False,
        bordercolor='grey',
        row=1, col=2
        )

    # Figure setup.
    fig.update_layout(
        # width=1200,
        height=300,
        margin_t=40,
        margin_b=0
        )
    # Axis labels:
    fig.update_layout(xaxis_title=col1_pretty)
    fig.update_layout(yaxis_title='Number of regions')
    fig.update_layout(xaxis2_title=col2_pretty)
    fig.update_layout(yaxis2_title='Number of regions')
    # Axis ticks to match colourbar ticks:
    fig.update_layout(xaxis=dict(
        tickmode='array',
        tickvals=[vmin_map1 - step_size_map1, *list(bins_map1),
                  vmax_map1 + step_size_map1]
        ))
    fig.update_layout(xaxis2=dict(
        tickmode='array',
        tickvals=[vmin_map2 - step_size_map2, *list(bins_map2),
                  vmax_map2 + step_size_map2]
        ))
    # Disable clicking legend to remove trace:
    fig.update_layout(legend_itemclick=False)
    fig.update_layout(legend_itemdoubleclick=False)

    # Options for the mode bar.
    # (which doesn't appear on touch devices.)
    plotly_config = {
        # Mode bar always visible:
        # 'displayModeBar': True,
        # Plotly logo in the mode bar:
        'displaylogo': False,
        # Remove the following from the mode bar:
        'modeBarButtonsToRemove': [
            # 'zoom',
            # 'pan',
            'select',
            # 'zoomIn',
            # 'zoomOut',
            'autoScale',
            'lasso2d'
            ],
        # Options when the image is saved:
        'toImageButtonOptions': {'height': None, 'width': None},
        }

    # Write to streamlit:
    st.plotly_chart(
        fig,
        use_container_width=True,
        config=plotly_config
        )
