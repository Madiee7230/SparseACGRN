import torch
from pyrosm import OSM
import math
import pandas as pd

def load_location_features(df, pbf_path, radius_m):
    # df has columns lat, lon
    osm = OSM(pbf_path)
    nodes, edges = osm.get_network(network_type="driving", nodes=True)

    features = []
    local_area_km2 = (2 * radius_m / 1000) ** 2    # square currently (because graph_from_point returns square graph)

    iteration = 0
    for _, row in df.iterrows():
        print(f'working on sensor {iteration}/{len(df)}')
        iteration = iteration + 1

        lat, lon = row['lat'], row['lon']
        utm_zone = int(math.floor((lon + 180) / 6) + 1)
        epsg_code = f'326{utm_zone}' if lat >= 0 else f'327{utm_zone}'

        angle_delta = radius_m / 111_000
        minlat, maxlat = lat - angle_delta, lat + angle_delta
        minlon, maxlon = lon - angle_delta, lon + angle_delta
        local_nodes = nodes[(nodes['lon'] >= minlon) & (nodes['lon'] <= maxlon) & (nodes['lat'] >= minlat) & (nodes['lat'] <= maxlat)]
        local_edges = edges.cx[minlon:maxlon, minlat:maxlat].to_crs(epsg_code)

        intersection_density = len(local_nodes) / local_area_km2
        street_density = local_edges.length.sum() / local_area_km2
        features.append([intersection_density, street_density])
    
    feature_tensor = torch.tensor(features, dtype=torch.float32)
    return feature_tensor


# Note that the osm.pbf data can be downloaded from https://download.geofabrik.de/
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate geographical sensor features"
    )

    parser.add_argument("sensor_locations")
    parser.add_argument("map_file")
    parser.add_argument("output_file")
    parser.add_argument("--radius-m", type=int, default=500)

    args = parser.parse_args()

    sensor_locations = pd.read_csv(args.sensor_locations)

    features = load_location_features(
        sensor_locations,
        args.map_file,
        args.radius_m
    )

    torch.save(features, args.output_file)
