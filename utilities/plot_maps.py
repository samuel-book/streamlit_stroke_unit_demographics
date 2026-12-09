"""
Functions for making plotly maps for Streamlit.
"""
import streamlit as st
import numpy as np
import base64, io  # for converting heatmap to image
import matplotlib.pyplot as plt  # for get_cmap
import plotly.graph_objs as go
from plotly.subplots import make_subplots
import plotly.io as pio
# Make sure this is set otherwise images saved from streamlit
# will be black only:
pio.templates.default = 'plotly'
# For image export:
# Check that Chrome is installed:
pio.get_chrome()
# Start one headless Chrome server and use it for all heatmaps.
# Faster than starting fresh every time the script is re-run.
# See kaleido docs README.
import kaleido
kaleido.start_sync_server()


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
        width='stretch',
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
        width='stretch',
        config=plotly_config
        )
