import pandas as pd
import logging
import time
from typing import Dict, Any, List, Optional, Tuple

from rwm_dataset_tools.database.connection import RWMDatabase
from rwm_dataset_tools.utils.geometry import parse_geojson_to_wkt

logger = logging.getLogger(__name__)

class RWMDataExtractor:
    def __init__(self, db: RWMDatabase, config: Dict[str, Any]):
        self.db = db
        self.config = config
        
    def _setup_combined_filter(self) -> Optional[str]:
        geojson_path = self.config['dataset'].get('geojson_filter_path')
        include_uploads = self.config['dataset'].get('include_uploads')
        
        if include_uploads is not None and len(include_uploads) == 0:
            include_uploads = None

        if not geojson_path and not include_uploads:
            return None

        temp_valid_images_table = "#RWM_Filter_ValidImages"
        cursor = self.db.connection.cursor()
        
        try:
            cursor.execute(f"CREATE TABLE {temp_valid_images_table} (Id INT PRIMARY KEY)")
            
            filters_applied = []

            # handle GeoJSON spatial filter
            if geojson_path:
                logger.info(f"Applying spatial filter from: {geojson_path}")
                wkts = parse_geojson_to_wkt(geojson_path)
                
                if wkts:
                    temp_poly_table = "#RWM_GeoFilter_Polys"
                    
                    cursor.execute(f"CREATE TABLE {temp_poly_table} (id INT IDENTITY(1,1) PRIMARY KEY, wkt NVARCHAR(MAX))")
                    
                    # batch insert WKTs
                    params = [(w,) for w in wkts]
                    cursor.executemany(f"INSERT INTO {temp_poly_table} (wkt) VALUES (?)", params)
                    
                    # spatial indexing
                    cursor.execute(f"ALTER TABLE {temp_poly_table} ADD geo GEOGRAPHY")
                    cursor.execute(f"UPDATE {temp_poly_table} SET geo = geography::STGeomFromText(wkt, 4326).MakeValid()")
                    cursor.execute(f"CREATE SPATIAL INDEX SP_Idx_Poly ON {temp_poly_table}(geo)")

                    # insert matching Image IDs into the main filter table
                    # the table is empty -> insert unique IDs found
                    logger.info("Executing spatial join to identify valid images...")
                    cursor.execute(f"""
                        INSERT INTO {temp_valid_images_table} (Id)
                        SELECT DISTINCT I.Id 
                        FROM [data].[Images] I
                        JOIN {temp_poly_table} P ON I.RecordingPointGeography.STIntersects(P.geo) = 1
                        WHERE I.IsDeleted = 0 
                          AND I.RecordingPointGeography IS NOT NULL 
                          AND I.RecordingPointGeography.STIsValid() = 1
                    """)
                    
                    cursor.execute(f"DROP TABLE {temp_poly_table}")
                    filters_applied.append("GeoJSON")
                else:
                    logger.warning("GeoJSON provided but no valid geometries found.")

            # handle explicit uploads inclusion ---
            if include_uploads:
                logger.info(f"Applying forced inclusion for {len(include_uploads)} Upload IDs.")
                
                ids_str = ','.join(str(int(uid)) for uid in include_uploads)
                
                if ids_str:
                    cursor.execute(f"""
                        INSERT INTO {temp_valid_images_table} (Id)
                        SELECT Id 
                        FROM [data].[Images]
                        WHERE UploadId IN ({ids_str}) 
                          AND IsDeleted = 0
                          AND Id NOT IN (SELECT Id FROM {temp_valid_images_table})
                    """)
                    filters_applied.append(f"Explicit Uploads ({len(include_uploads)} IDs)")

            cursor.execute(f"SELECT COUNT(*) FROM {temp_valid_images_table}")
            total_count = cursor.fetchone()[0]
            
            if total_count == 0:
                logger.warning(f"Filters applied ({', '.join(filters_applied)}) resulted in 0 images! Dataset will be empty.")
            else:
                logger.info(f"Combined filter ready. Total valid images: {total_count}")

            self.db.connection.commit()
            return temp_valid_images_table

        except Exception as e:
            logger.error(f"Failed to setup combined filter: {e}")
            try:
                cursor.execute(f"IF OBJECT_ID('tempdb..{temp_valid_images_table}') IS NOT NULL DROP TABLE {temp_valid_images_table}")
            except:
                pass
            raise

    def get_annotation_data(self) -> pd.DataFrame:
        blacklist_plant_ids = [-12, -7, 0, 148, 150, 151, 994]
        blacklist_str = ', '.join(str(id) for id in blacklist_plant_ids)
        
        filter_table = self._setup_combined_filter()
        
        join_clause = ""
        if filter_table:
            join_clause = f"INNER JOIN {filter_table} sf ON [data].[Images].[Id] = sf.Id"

        query = f"""
        SELECT
            [data].[AnnotationData].[Id],
            [UploadId],
            [FileName],
            [data].[Images].[Id] as ImageId, -- Explicitly qualify ImageId
            [PlantId],
            TRIM([data].[PlantInfo].[EPPOCode]) AS EPPOCode,
            [NameEnglish],
            [GrowthStage],
            [Width],
            [Height],
            [PolyData],
            [BrushSize],
            [MinX],
            [MinY],
            [MaxX],
            [MaxY],
            [AnnotationModelId],
            [UseForTraining],
            [ClassificationModelId],
            [Approved],
            [GrownWeed],
            [cotyledon]
         FROM
            [data].[Images]
            {join_clause} -- Inject filter join here
            INNER JOIN [data].[Annotations] ON ([data].[Annotations].[ImageId] = [data].[Images].[Id])
            LEFT JOIN [data].[AnnotationData] ON ([data].[AnnotationData].[AnnotationId] = [data].[Images].[Id])
            LEFT JOIN [data].[PlantInfo] ON ([AnnotationData].[PlantId] = [data].[PlantInfo].[Id])
            LEFT JOIN [data].[Uploads]  ON ([data].[Images].[UploadId] = [data].[Uploads].[Id])
         WHERE
            [data].[Images].[IsDeleted] = 0
            AND [data].[Uploads].[IsDeleted] = 0
            AND ([data].[AnnotationData].IsTemporary = 0 OR [data].[AnnotationData].IsTemporary is NULL)
            AND [data].[Annotations].[UseForTraining] = 1
            AND [data].[AnnotationData].[PlantId] NOT IN ({blacklist_str})
        """
        
        logger.debug("SQL Query for fetching annotations:")
        logger.debug(query)
        
        try:
            count_query = """
            SELECT COUNT(*) AS count FROM [data].[Images]
            INNER JOIN [data].[Annotations] ON ([data].[Annotations].[ImageId] = [data].[Images].[Id])
            WHERE [data].[Images].[IsDeleted] = 0
            AND [data].[Annotations].[UseForTraining] = 1
            """
            count_result = self.db.execute_query(count_query)
            img_count = count_result.iloc[0]['count']
            logger.info(f"Found {img_count} images with UseForTraining=1 in the database (Global)")
            
            if img_count == 0:
                logger.error("No images with UseForTraining=1 found in database!")
                return pd.DataFrame()
        except Exception as e:
            logger.error(f"Error checking for training images: {e}")

        logger.info("Fetching annotation data from database...")
        try:
            start_time = time.time()
            data = pd.read_sql(query, self.db.connection)
            elapsed = time.time() - start_time
            
            if len(data) == 0:
                logger.error("Query returned zero annotations!")
                if filter_table:
                    logger.error("This is likely because the filters (GeoJSON/Uploads) excluded all training images.")
            else:
                logger.info(f"Fetched {len(data)} annotation records in {elapsed:.2f} seconds")
                logger.info(f"Data includes {data['ImageId'].nunique()} unique images")
            
            if filter_table:
                try:
                    cursor = self.db.connection.cursor()
                    cursor.execute(f"DROP TABLE {filter_table}")
                    self.db.connection.commit()
                    logger.debug("Cleaned up filter temp table.")
                except Exception as e:
                    logger.warning(f"Failed to drop temp table {filter_table}: {e}")

            return data
            
        except Exception as e:
            logger.error(f"Error executing annotation query: {e}")
            raise
        
    def filter_held_back_images(self, data: pd.DataFrame) -> pd.DataFrame:
        held_back_images = self.config['dataset']['held_back_images']
        before_len = len(data)
        data = data[~data['ImageId'].isin(held_back_images)]
        logger.info(f"Filtered out held back images: {before_len} -> {len(data)} annotations")
        return data
        
    def get_upload_ids_for_image_ids(self, image_ids: List[int]) -> Dict[int, int]:
        image_ids_str = ', '.join(str(id) for id in image_ids)
        if not image_ids_str: return {}
        
        query = f"""
        SELECT [Id] AS ImageId, [UploadId]
        FROM [data].[Images]
        WHERE [Id] IN ({image_ids_str})
        """
        
        result = self.db.execute_query(query)
        return dict(zip(result['ImageId'], result['UploadId']))
        
    def get_image_path(self, upload_id: int, filename: str) -> str:
        rwm_data_path = self.config['paths']['rwm_data']
        return f"{rwm_data_path}/{upload_id}/{filename}"