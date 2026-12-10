import marimo

__
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import anywidget
    import datetime
    import struct
    import traitlets
    import zipfile
    import zlib
    import osmnx as ox
    import pandas as pd
    import geopandas as gpd
    import numpy as np
    import shapely
    import matplotlib.pyplot as plt
    import leafmap.kepler as leafmap
    import r5py
    from pathlib import Path

    return (
        Path,
        anywidget,
        datetime,
        gpd,
        leafmap,
        mo,
        np,
        ox,
        pd,
        plt,
        r5py,
        shapely,
        struct,
        traitlets,
        zipfile,
        zlib,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Service areas in Graz with r5py

    Click a point on the map, choose travel time limits and an arrival or departure time, and see the service areas.
    `r5py` combines a street network with a public transport timetable (GTFS). OSMnx alone cannot do this,
    because OpenStreetMap contains no timetables.

    **Before you start**

    - Install Java (JDK 21 or newer) and the packages `r5py` and `anywidget`.
    - Download a GTFS feed for Styria (Verkehrsverbund Steiermark, via the
      [Mobilitätsverbünde Österreich open-data portal](https://data.mobilitaetsverbuende.at)) and put the zip file into `data/gtfs/`.
    - The street network is downloaded with OSMnx in the first run. No OSM file is needed.

    [1: Study area](#1-study-area) · [2: Street network](#2-street-network) · [3: Timetable](#3-timetable) · [4: Choose a point](#4-choose-a-point-and-parameters) · [5: Service areas](#5-service-areas)
    """)
    return


@app.cell
def _(Path):
    study_place = "Graz, Austria"
    buffer_m = 2000  # Extra margin around the city boundary, in metres.
    gtfs_folder = Path("data/gtfs")
    pbf_path = Path("data/graz_osmnx.osm.pbf")  # Written once, then re-used.
    return buffer_m, gtfs_folder, pbf_path, study_place


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="1-study-area"></a>
    # 1. Study area

    OSMnx geocodes the place name and returns its boundary polygon. The bounding box is
    **west, south, east, north** in degrees. We add a margin, so that walking connections at the city edge still work.
    """)
    return


@app.cell
def _(ox, study_place):
    district = ox.geocode_to_gdf(study_place)
    study_bbox = tuple(district.total_bounds)
    print(district["display_name"].iloc[0])
    print("Bounding box:", study_bbox)
    district.plot(facecolor="none", edgecolor="black")
    return (district,)


@app.cell
def _(buffer_m, district):
    # Buffer in a metric CRS (UTM 33N covers Graz), then return to longitude/latitude.
    download_area = district.to_crs(32633).buffer(buffer_m).to_crs(4326)
    download_bbox = tuple(download_area.total_bounds)
    print("Download bounding box:", download_bbox)
    return (download_bbox,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="2-street-network"></a>
    # 2. Street network

    Request every public way (`network_type="all"`). `simplify=False` keeps all OSM nodes and
    `retain_all=True` keeps disconnected components. OSMnx keeps only some OSM tags,
    so we ask it to keep a few more that matter for walking.
    """)
    return


@app.cell
def _(download_bbox, ox):
    ox.settings.useful_tags_way = sorted(
        set(ox.settings.useful_tags_way)
        | {"foot", "bicycle", "sidewalk", "cycleway", "motor_vehicle", "surface"}
    )
    network_raw = ox.graph_from_bbox(
        download_bbox, network_type="all", simplify=False, retain_all=True,
    )
    network_nodes, network_edges = ox.graph_to_gdfs(
        network_raw, node_geometry=False, fill_edge_geometry=False,
    )
    print("Nodes:", len(network_nodes), "Directed edges:", len(network_edges))
    network_edges[["highway", "oneway", "length"]].head()
    return network_edges, network_nodes


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## From a graph to an `.osm.pbf` file

    r5py can only read OSM data stored as `.osm.pbf`, and OSMnx cannot write that format.
    The next two cells write it directly, without extra packages. A PBF file is a sequence of
    blocks. Each block is a [protocol buffer](https://wiki.openstreetmap.org/wiki/PBF_Format) message compressed with zlib.

    - Nodes are stored first, sorted by ID, with coordinates in units of 1e-7 degrees.
    - Ways come next. Each graph edge becomes a way with two nodes and its tags (`highway`, `oneway`, ...).
    - Two-way streets appear twice in the graph. We keep only one of the two edges.
    """)
    return


@app.cell
def _(struct, zlib):
    def varint(number):
        # Protocol buffers store integers in 7-bit groups.
        out = bytearray()
        while number > 127:
            out.append((number & 127) | 128)
            number >>= 7
        out.append(number)
        return bytes(out)

    def zigzag(number):
        # Signed numbers: 0, -1, 1, -2 ... become 0, 1, 2, 3 ...
        return (number << 1) ^ (number >> 63)

    def message_field(field, payload):
        # A field with a length: sub-message, string, bytes or packed numbers.
        return varint(field << 3 | 2) + varint(len(payload)) + payload

    def number_field(field, number):
        # A field holding a single integer.
        return varint(field << 3) + varint(number)

    def packed_signed(numbers):
        return b"".join(varint(zigzag(n)) for n in numbers)

    def packed_unsigned(numbers):
        return b"".join(varint(n) for n in numbers)

    def delta(numbers):
        # Store the difference to the previous number; this is much smaller.
        previous = 0
        out = []
        for n in numbers:
            out.append(n - previous)
            previous = n
        return out

    def file_block(block_type, content):
        # Every block = 4-byte header length, header, then the compressed data.
        blob = number_field(2, len(content)) + message_field(3, zlib.compress(content))
        header = message_field(1, block_type) + number_field(3, len(blob))
        return struct.pack(">I", len(header)) + header + blob

    return (
        delta,
        file_block,
        message_field,
        number_field,
        packed_signed,
        packed_unsigned,
    )


@app.cell
def _(
    delta,
    file_block,
    message_field,
    np,
    number_field,
    ox,
    packed_signed,
    packed_unsigned,
    pd,
):
    def string_table(strings):
        # All tag texts of a block are stored once. Index 0 must be an empty string.
        # This is the complete "stringtable" field (number 1) of a block.
        return message_field(1, b"".join(message_field(1, s) for s in strings))

    def node_block(ids, lons, lats):
        dense = (
            message_field(1, packed_signed(delta(ids)))
            + message_field(8, packed_signed(delta(lats)))
            + message_field(9, packed_signed(delta(lons)))
        )
        group = message_field(2, dense)
        return string_table([b""]) + message_field(2, group)

    def way_block(ways):
        # ways: list of (way_id, node_ids, tags) with tags as a dictionary of text.
        strings = [b""]
        index = {}
        group = b""
        for way_id, refs, tags in ways:
            keys = []
            values = []
            for key, value in tags.items():
                for text in (key, value):
                    if text not in index:
                        index[text] = len(strings)
                        strings.append(text.encode("utf-8"))
                keys.append(index[key])
                values.append(index[value])
            way = (
                number_field(1, way_id)
                + message_field(2, packed_unsigned(keys))
                + message_field(3, packed_unsigned(values))
                + message_field(8, packed_signed(delta(refs)))
            )
            group += message_field(3, way)
        return string_table(strings) + message_field(2, group)

    def clean_tag(value):
        # Turn a graph attribute into a valid OSM tag value, or None.
        if isinstance(value, (list, tuple, set)):
            parts = [str(v) for v in value if pd.notna(v)]
            return ";".join(parts) if parts else None
        if isinstance(value, (bool, np.bool_)):
            return "yes" if value else "no"
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return None
        return str(value)

    def write_pbf(nodes, edges, path, block_size=8000):
        # - Write to a temporary file first, so a failed run leaves no broken file.
        # - Write the header, then all nodes, then all ways.
        # - Return the number of nodes and ways.
        skip = {"osmid", "reversed", "length", "geometry", "area", "landuse", "est_width"}
        tag_columns = [
            c for c in edges.columns if c in set(ox.settings.useful_tags_way) and c not in skip
        ]
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".part")

        nodes = nodes.sort_index()
        ids = nodes.index.to_numpy()
        lons = np.round(nodes["x"].to_numpy() * 1e7).astype("int64")
        lats = np.round(nodes["y"].to_numpy() * 1e7).astype("int64")

        way_count = 0
        with open(temporary, "wb") as file:
            header = (
                message_field(4, b"OsmSchema-V0.6")
                + message_field(4, b"DenseNodes")
                + message_field(16, b"osmnx-marimo-notebook")
            )
            file.write(file_block(b"OSMHeader", header))

            for start in range(0, len(ids), block_size):
                part = slice(start, start + block_size)
                content = node_block(ids[part].tolist(), lons[part].tolist(), lats[part].tolist())
                file.write(file_block(b"OSMData", content))

            batch = []
            for record in edges.reset_index().to_dict("records"):
                reverse_flag = record.get("reversed")
                if isinstance(reverse_flag, (bool, np.bool_)) and reverse_flag:
                    continue  # The other direction of a two-way street.
                if record["u"] == record["v"]:
                    continue
                tags = {}
                for column in tag_columns:
                    value = clean_tag(record.get(column))
                    if value is None:
                        continue
                    if column == "highway":
                        value = value.split(";")[0]
                    tags[column] = value
                if "highway" not in tags:
                    continue
                way_count += 1
                batch.append((way_count, [int(record["u"]), int(record["v"])], tags))
                if len(batch) == block_size:
                    file.write(file_block(b"OSMData", way_block(batch)))
                    batch = []
            if batch:
                file.write(file_block(b"OSMData", way_block(batch)))

        temporary.replace(path)
        return len(ids), way_count

    return (write_pbf,)


@app.cell
def _(network_edges, network_nodes, pbf_path, write_pbf):
    # Skip the writing if the file exists from an earlier run. Delete it to rebuild.
    if pbf_path.exists():
        print("Re-using", pbf_path)
    else:
        _n_nodes, _n_ways = write_pbf(network_nodes, network_edges, pbf_path)
        print("Wrote", pbf_path, "with", _n_nodes, "nodes and", _n_ways, "ways")
    osm_file = pbf_path
    return (osm_file,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="3-timetable"></a>
    # 3. Timetable

    A GTFS feed is only valid for a period. We read it from the feed's calendar files, so that the date picker
    later only offers days with service. Feeds use `calendar.txt`, `calendar_dates.txt`, or both.
    """)
    return


@app.cell
def _(gtfs_folder, mo):
    gtfs_files = sorted(gtfs_folder.glob("*.zip"))
    mo.stop(not gtfs_files, mo.md("Add a GTFS zip file to `data/gtfs/` and run this cell again."))
    print("GTFS feeds:", [file.name for file in gtfs_files])
    return (gtfs_files,)


@app.cell
def _(gtfs_files, mo, pd, zipfile):
    def read_service_dates(zip_path):
        dates = []
        with zipfile.ZipFile(zip_path) as feed:
            names = set(feed.namelist())
            if "calendar.txt" in names:
                with feed.open("calendar.txt") as file:
                    calendar = pd.read_csv(file, dtype=str, encoding="utf-8-sig")
                dates += list(pd.to_datetime(calendar["start_date"], format="%Y%m%d"))
                dates += list(pd.to_datetime(calendar["end_date"], format="%Y%m%d"))
            if "calendar_dates.txt" in names:
                with feed.open("calendar_dates.txt") as file:
                    exceptions = pd.read_csv(file, dtype=str, encoding="utf-8-sig")
                added = exceptions[exceptions["exception_type"].str.strip() == "1"]
                dates += list(pd.to_datetime(added["date"], format="%Y%m%d"))
        return dates

    _all_dates = []
    for _file in gtfs_files:
        _all_dates += read_service_dates(_file)
    mo.stop(not _all_dates, mo.md("No service dates found in the GTFS feed."))
    feed_start = min(_all_dates).date()
    feed_end = max(_all_dates).date()
    print("The timetable covers", feed_start, "to", feed_end)
    return feed_end, feed_start


@app.cell
def _(gtfs_files, osm_file, r5py):
    # Reads the street network and the timetable and builds the routing graph.
    # This is the slowest step. It runs once; changing the controls below does not repeat it.
    # If it fails with a Java error, check `java -version` (JDK 21 or newer is needed).
    transport_network = r5py.TransportNetwork(
        str(osm_file),
        [str(file) for file in gtfs_files],
    )
    return (transport_network,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="4-choose-a-point-and-parameters"></a>
    # 4. Choose a point and parameters

    The map below is a small [anywidget](https://anywidget.dev) with a Leaflet map (it needs an internet connection).
    A click moves the red dot and stores its position in the traits `lat` and `lon`.
    The blue rectangle marks the area with a street network; click inside it.

    Nothing is computed until you press the button. If you change a control afterwards, the result disappears and you press the button again.
    """)
    return


@app.cell
def _(anywidget, traitlets):
    class ClickMap(anywidget.AnyWidget):
        # JavaScript that runs in the browser.
        _esm = """
        import L from "https://esm.sh/leaflet@1.9.4";

        function render({ model, el }) {
          // Leaflet needs its own stylesheet.
          const css = document.createElement("link");
          css.rel = "stylesheet";
          css.href = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.css";
          el.appendChild(css);

          const div = document.createElement("div");
          div.style.height = "420px";
          div.style.width = "100%";
          // Leaflet uses very high z-index values. This keeps them inside the map,
          // so the dropdown menus of the other controls open on top of it.
          div.style.position = "relative";
          div.style.zIndex = "0";
          div.style.isolation = "isolate";
          el.appendChild(div);

          const map = L.map(div).setView([model.get("lat"), model.get("lon")], 12);
          L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
            maxZoom: 19,
            attribution: "&copy; OpenStreetMap contributors",
          }).addTo(map);

          // Blue rectangle: area with a downloaded street network.
          const b = model.get("bbox");
          if (b.length === 4) {
            L.rectangle([[b[1], b[0]], [b[3], b[2]]], { color: "#3388ff", weight: 1, fill: false }).addTo(map);
          }

          // Red dot: the selected origin. A click moves it and saves the position.
          const dot = L.circleMarker([model.get("lat"), model.get("lon")], {
            radius: 8, color: "white", weight: 2, fillColor: "red", fillOpacity: 1,
          }).addTo(map);
          map.on("click", (event) => {
            dot.setLatLng(event.latlng);
            model.set("lat", event.latlng.lat);
            model.set("lon", event.latlng.lng);
            model.save_changes();
          });

          // The map must measure its container again once it is visible.
          setTimeout(() => map.invalidateSize(), 200);
        }

        export default { render };
        """

        # Synced values: Python and JavaScript both see them.
        lat = traitlets.Float(47.0724).tag(sync=True)  # Start: Graz Hauptbahnhof.
        lon = traitlets.Float(15.4172).tag(sync=True)
        bbox = traitlets.List([]).tag(sync=True)

    return (ClickMap,)


@app.cell
def _(r5py):
    # The same travel time limits can be used for any of these modes.
    mode_options = {
        "Public transport + walking": [r5py.TransportMode.TRANSIT, r5py.TransportMode.WALK],
        "Walking only": [r5py.TransportMode.WALK],
        "Cycling only": [r5py.TransportMode.BICYCLE],
    }
    return (mode_options,)


@app.cell
def _(
    ClickMap,
    datetime,
    download_bbox,
    feed_end,
    feed_start,
    mo,
    mode_options,
):
    # Default date: today if the timetable covers it, otherwise the closest valid day.
    # Then move to a weekday, so that the default shows a normal service pattern.
    _default_date = min(max(datetime.date.today(), feed_start), feed_end)
    while _default_date.weekday() >= 5 and _default_date < feed_end:
        _default_date += datetime.timedelta(days=1)

    _times = [f"{hour:02d}:{minute:02d}" for hour in range(24) for minute in (0, 15, 30, 45)]

    click_map = mo.ui.anywidget(ClickMap(bbox=[float(v) for v in download_bbox]))
    limits_input = mo.ui.multiselect(
        {f"{m} min": m for m in (5, 10, 15, 20, 30, 45, 60, 90)},
        value=["10 min", "20 min", "30 min"],
        label="Travel time limits",
    )
    mode_input = mo.ui.dropdown(
        list(mode_options), value="Public transport + walking", label="Mode",
    )
    meaning_input = mo.ui.dropdown(
        ["Arrive at the point by", "Depart from the point at"],
        value="Arrive at the point by",
        label="The time below means",
    )
    date_input = mo.ui.date(start=feed_start, stop=feed_end, value=_default_date, label="Date")
    time_input = mo.ui.dropdown(_times, value="08:30", label="Time")
    window_input = mo.ui.slider(5, 60, step=5, value=10, label="Time window, min (departure only)")
    speed_input = mo.ui.slider(3.0, 6.0, step=0.2, value=3.6, label="Walking speed, km/h")
    rides_input = mo.ui.slider(1, 6, step=1, value=4, label="Max. rides")
    resolution_input = mo.ui.dropdown(
        {"100 m (detailed, slow)": 100, "200 m": 200, "400 m (fast)": 400},
        value="400 m (fast)",
        label="Grid resolution",
    )
    run_button = mo.ui.run_button(label="Compute service areas")

    mo.vstack(
        [
            click_map,
            limits_input,
            mode_input,
            meaning_input,
            mo.hstack([date_input, time_input], justify="start"),
            mo.hstack([window_input, speed_input, rides_input], justify="start"),
            resolution_input,
            run_button,
        ]
    )
    return (
        click_map,
        date_input,
        limits_input,
        meaning_input,
        mode_input,
        resolution_input,
        rides_input,
        run_button,
        speed_input,
        time_input,
        window_input,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - **Arrive at the point by:** the areas show where you can start from to reach the clicked point on time.
      r5py can only route forward in time and has no arrival-time option, so the notebook asks the opposite question
      for every time limit: if you leave at *arrival time − limit*, do you reach the point by the arrival time?
      Waiting at a stop is allowed. With public transport this means one routing round per limit, which is slower.
      Start with the 400 m grid.
    - **Depart from the point at:** the areas show where you get **to** from the clicked point. r5py looks at all
      departures inside the time window and takes the **median** travel time, so waiting for infrequent lines counts.
    - **Walking and cycling** do not depend on the clock, and the way back takes about as long as the way there,
      so both settings use one routing round from the point.
    """)
    return


@app.cell
def _(
    click_map,
    date_input,
    datetime,
    download_bbox,
    limits_input,
    meaning_input,
    mo,
    mode_input,
    mode_options,
    resolution_input,
    rides_input,
    run_button,
    speed_input,
    time_input,
    window_input,
):
    # The button is only True in the run it triggers. Any later change of a control
    # stops here, so the old result disappears instead of staying outdated.
    mo.stop(
        not run_button.value,
        mo.md("Click on the map, set the parameters and press **Compute service areas**."),
    )
    origin_lat = click_map.value["lat"]
    origin_lon = click_map.value["lon"]
    limits = sorted(limits_input.value)
    mo.stop(not limits, mo.md("Select at least one travel time limit."))

    _west, _south, _east, _north = download_bbox
    mo.stop(
        not (_west <= origin_lon <= _east and _south <= origin_lat <= _north),
        mo.md("The point is outside the downloaded street network. Click inside the blue rectangle."),
    )

    transport_modes = mode_options[mode_input.value]
    arrival_mode = meaning_input.value.startswith("Arrive")
    clock_time = datetime.datetime.combine(
        date_input.value, datetime.time.fromisoformat(time_input.value),
    )
    window = window_input.value
    walk_speed = speed_input.value
    max_rides = rides_input.value
    resolution = resolution_input.value

    print(f"Point (lat, lon): {origin_lat:.5f}, {origin_lon:.5f}")
    print("Mode:", mode_input.value)
    print(meaning_input.value, clock_time)
    print("Limits, min:", limits)
    return (
        arrival_mode,
        clock_time,
        limits,
        max_rides,
        origin_lat,
        origin_lon,
        resolution,
        transport_modes,
        walk_speed,
        window,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <a id="5-service-areas"></a>
    # 5. Service areas

    ## Travel times to a grid

    r5py computes the travel time between the clicked point and every point of a regular grid
    (`TravelTimeMatrix`). The grid covers the downloaded street network. Points far from any street
    get no travel time. The result is one number per grid point: the smallest of your time limits it meets.
    """)
    return


@app.cell
def _(gpd, np, shapely):
    def make_grid(bbox, resolution):
        # - Project the bounding box to a metric CRS (UTM 33N covers Graz).
        # - Place a point at the centre of every grid cell.
        # - Return the points with a unique id.
        west, south, east, north = (
            gpd.GeoSeries([shapely.box(*bbox)], crs=4326).to_crs(32633).total_bounds
        )
        xs = np.arange(west, east, resolution) + resolution / 2
        ys = np.arange(south, north, resolution) + resolution / 2
        xx, yy = np.meshgrid(xs, ys)
        return gpd.GeoDataFrame(
            {"id": np.arange(xx.size)},
            geometry=gpd.points_from_xy(xx.ravel(), yy.ravel()),
            crs=32633,
        )

    return (make_grid,)


@app.cell
def _(pd):
    def to_minutes(table):
        # The column is called "travel_time" (older versions: "travel_time_p50").
        # Newer versions may return a timedelta instead of minutes.
        column = [c for c in table.columns if c.startswith("travel_time")][0]
        minutes = table[column]
        if pd.api.types.is_timedelta64_dtype(minutes):
            minutes = minutes.dt.total_seconds() / 60
        return pd.to_numeric(minutes, errors="coerce")

    return (to_minutes,)


@app.cell
def _(datetime, pd, r5py, to_minutes, transport_network):
    def times_from_point(point, grid, clock_time, window, limit, modes, speed, rides):
        # One origin, many destinations: a single routing round.
        # percentiles=[50] gives the median over all departures in the time window.
        # snap_to_network=True moves points that are not on a street to the nearest street.
        # r5py returns its own DataFrame subclass; pd.DataFrame(...) makes it a plain table.
        table = pd.DataFrame(
            r5py.TravelTimeMatrix(
                transport_network,
                origins=point,
                destinations=grid.to_crs(4326),
                snap_to_network=True,
                departure=clock_time,
                departure_time_window=datetime.timedelta(minutes=window),
                percentiles=[50],
                transport_modes=modes,
                max_time=datetime.timedelta(minutes=limit),
                speed_walking=speed,
                max_public_transport_rides=rides,
            )
        )
        print("Grid points:", len(grid), "| rows returned:", len(table))
        if table.empty:
            return pd.DataFrame({"id": [], "minutes": []})
        return pd.DataFrame({"id": table["to_id"], "minutes": to_minutes(table)})

    def times_to_point(point, grid, arrival, limits, modes, speed, rides):
        # r5py can only route forward in time, so we ask the opposite question for each limit:
        # - Leave at (arrival - limit), the latest start that still allows `limit` minutes.
        # - Waiting at a stop is allowed, so reaching the point within `limit` minutes
        #   of that start means arriving on time.
        # - Largest limit first. A point that fails for a larger limit also fails for a smaller
        #   one, so only the points that passed are routed again.
        candidates = grid
        rows = []
        for limit in sorted(limits, reverse=True):
            if candidates.empty:
                break
            table = pd.DataFrame(
                r5py.TravelTimeMatrix(
                    transport_network,
                    origins=candidates.to_crs(4326),
                    destinations=point,
                    snap_to_network=True,
                    departure=arrival - datetime.timedelta(minutes=limit),
                    departure_time_window=datetime.timedelta(minutes=1),
                    percentiles=[50],
                    transport_modes=modes,
                    max_time=datetime.timedelta(minutes=limit),
                    speed_walking=speed,
                    max_public_transport_rides=rides,
                )
            )
            if table.empty:
                break
            on_time = table.loc[to_minutes(table) <= limit, "from_id"]
            candidates = candidates[candidates["id"].isin(on_time)]
            print("Limit", limit, "min:", len(candidates), "of", len(grid), "grid points arrive on time")
            rows.append(pd.DataFrame({"id": candidates["id"], "minutes": limit}))
        if not rows:
            return pd.DataFrame({"id": [], "minutes": []})
        return pd.concat(rows).groupby("id", as_index=False)["minutes"].min()

    return times_from_point, times_to_point


@app.cell
def _(
    arrival_mode,
    clock_time,
    download_bbox,
    gpd,
    limits,
    make_grid,
    max_rides,
    mo,
    origin_lat,
    origin_lon,
    r5py,
    resolution,
    times_from_point,
    times_to_point,
    transport_modes,
    walk_speed,
    window,
):
    origin = gpd.GeoDataFrame(
        {"id": [1]}, geometry=gpd.points_from_xy([origin_lon], [origin_lat]), crs=4326,
    )
    grid_utm = make_grid(download_bbox, resolution)

    if arrival_mode and r5py.TransportMode.TRANSIT in transport_modes:
        # Public transport with an arrival time: many origins, one destination.
        _results = times_to_point(
            origin, grid_utm, clock_time, limits, transport_modes, walk_speed, max_rides,
        )
    else:
        # Departure time, or walking/cycling (the clock does not matter): one origin, many destinations.
        _results = times_from_point(
            origin, grid_utm, clock_time, window, max(limits), transport_modes, walk_speed, max_rides,
        )

    mo.stop(
        _results.empty or _results["minutes"].isna().all(),
        mo.md("Nothing was reached. Try another point, time or mode."),
    )

    # Left join: grid points without a result stay NaN, meaning "not reached".
    grid_times = grid_utm.merge(_results, on="id", how="left")
    print("Reached grid points:", grid_times["minutes"].notna().sum(), "/", len(grid_times))
    grid_times["minutes"].describe()
    return grid_times, origin


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## From points to areas

    For each time limit we take all grid points reached within that time. Every point stands for a square
    grid cell, so we draw a square around it and merge the squares into one area.
    The larger areas contain the smaller ones, so they are listed first and drawn first.
    """)
    return


@app.cell
def _(gpd):
    def service_area_polygons(grid_times, limits, resolution):
        # - Loop over the limits, largest first.
        # - Keep the grid points reached within the limit.
        # - Buffer each point by half a cell (square caps) and merge the squares.
        # - Return one row per limit with its area polygon.
        rows = []
        for limit in sorted(limits, reverse=True):
            reached = grid_times.loc[grid_times["minutes"] <= limit]
            if reached.empty:
                continue
            cells = reached.geometry.buffer(resolution / 2, cap_style="square")
            rows.append({"minutes": limit, "geometry": cells.union_all()})
        return gpd.GeoDataFrame(rows, geometry="geometry", crs=grid_times.crs)

    return (service_area_polygons,)


@app.cell
def _(grid_times, limits, resolution, service_area_polygons):
    service_areas = service_area_polygons(grid_times, limits, resolution)
    service_areas["area_km2"] = (service_areas.area / 1e6).round(2)  # UTM: metres
    service_areas[["minutes", "area_km2"]]
    return (service_areas,)


@app.cell
def _(arrival_mode, district, np, origin, plt, service_areas):
    _fig, _ax = plt.subplots(figsize=(8, 8))
    district.to_crs(32633).boundary.plot(ax=_ax, color="black", linewidth=1)

    # Largest area first (light), smallest last (dark), so all stay visible.
    _colors = plt.cm.viridis_r(np.linspace(0, 1, len(service_areas)))
    for _i, _color in enumerate(_colors):
        service_areas.iloc[[_i]].plot(ax=_ax, color=_color, alpha=0.7)
    origin.to_crs(32633).plot(ax=_ax, marker="*", color="red", markersize=250, zorder=5)

    _minx, _miny, _maxx, _maxy = service_areas.total_bounds
    _ax.set_xlim(_minx - 1000, _maxx + 1000)
    _ax.set_ylim(_miny - 1000, _maxy + 1000)
    _ax.legend(
        handles=[plt.Rectangle((0, 0), 1, 1, color=_c, alpha=0.7) for _c in _colors],
        labels=[f"≤ {_m} min" for _m in service_areas["minutes"]],
        loc="lower right",
    )
    _ax.set_axis_off()
    _ax.set_title(
        "Where you can start from to reach the red star"
        if arrival_mode
        else "Where you get to from the red star"
    )
    _fig
    return


@app.cell
def _(district, leafmap, origin, service_areas):
    service_map = leafmap.Map()
    service_map.add_gdf(origin, layer_name="Origin")
    service_map.add_gdf(service_areas.to_crs(4326), layer_name="Service areas")
    service_map.add_gdf(district, layer_name="Boundary")
    service_map
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Try this

    - Click a point on a tram line and another one in a quiet district. Compare the shapes of the areas.
    - Compare a weekday at 08:30 with a Sunday at 08:30. Which areas shrink?
    - Compare "Arrive at the point by" with "Depart from the point at" for the same point and time.
      Where do the areas differ, and why? (Hint: timetables are directional.)
    - Switch the mode to walking and then to cycling. Where does public transport help most?
    - In the departure setting, increase the time window to 30 minutes.
      What changes for places served by infrequent buses?
    - Use a finer grid. How do the area values change?

    These are modelled travel times, not measured trips. The areas are only as good as the OSM street network
    and the GTFS feed. In the arrival setting, a limit of 30 min means: leave at the latest possible moment
    to arrive on time, with at most 30 minutes between the start of the search and the arrival.
    If Kepler does not render, use the Matplotlib map above.
    """)
    return


if __name__ == "__main__":
    app.run()
