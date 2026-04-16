import logging
import json
from typing import List, Optional
from shapely.geometry import shape, MultiPolygon, Polygon
from shapely.ops import transform, orient

logger = logging.getLogger(__name__)

def force_2d(geom):
    if geom.is_empty:
        return geom
    if geom.has_z:
        return transform(lambda x, y, z=None: (x, y), geom)
    return geom

def fix_geometry(geom: shape) -> shape:
    if not geom.is_valid:
        geom = geom.buffer(0)
        if not geom.is_valid:
            logger.warning("Geometry could not be fixed with buffer(0).")
            return geom

    g = force_2d(geom)

    if isinstance(g, MultiPolygon):
        corrected_polygons = [orient(p, 1.0) for p in g.geoms]
        return MultiPolygon(corrected_polygons)
    elif isinstance(g, Polygon):
        return orient(g, 1.0)
    else:
        return g

def parse_geojson_to_wkt(geojson_path: str) -> List[str]:
    wkts = []
    try:
        with open(geojson_path, 'r') as f:
            data = json.load(f)
        
        features = data.get('features', [])
        if not features and data.get('type') == 'Feature':
            features = [data]
        elif not features and data.get('type') in ['Polygon', 'MultiPolygon']:
             features = [{'geometry': data}]

        for i, feature in enumerate(features):
            geometry = feature.get('geometry')
            if not geometry:
                continue
            try:
                geom_shape = shape(geometry)
                fixed_geom = fix_geometry(geom_shape)
                if not fixed_geom.is_empty:
                    wkts.append(fixed_geom.wkt)
            except Exception as e:
                logger.warning(f"Could not process feature {i} in GeoJSON: {e}")
                continue
                
        return wkts
    except Exception as e:
        logger.error(f"Failed to parse GeoJSON file {geojson_path}: {e}")
        raise