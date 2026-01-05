import os
import glob
import json
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms as T

import geopandas as gpd
from shapely.geometry import Polygon, MultiPolygon, LineString, MultiLineString, GeometryCollection

from src.utils.utils import sort_polygons
from src.utils.augmentations import Augmentations


class LRSAMap(Dataset):
    """
    Read:
      - image: PNG/JPG (RGB)
      - annotation: per-image GeoJSON (pixel coordinates), each feature has:
          geometry: Polygon / LineString (or Multi*/GeometryCollection)
          properties: class_id (int) preferred; class_name optional

    Return dict keys are kept the same as your original WHU_OHS:
      {
        "image": Tensor[C,H,W],
        "vtx_list": List[Tensor[N,2]] or List[np.ndarray],
        "labels": Tensor[num_inst],
        "vertices_flat": [],
        "img_id": int,
        "img_info": dict
      }
    """

    def __init__(
        self,
        img_dir: str,
        geojson_dir: str,
        output_size=224,
        rand_augs=False,
        sort_polygons_flag=True,
        normalize_ims=True,
        custom_transforms=None,
        img_exts=(".png", ".jpg", ".jpeg"),
        geo_exts=(".geojson", ".json"),
        geo_engine=None,  # set "fiona" if you want; None uses default
        **kwargs
    ):
        self.img_dir = img_dir
        self.geojson_dir = geojson_dir
        self.output_size = (output_size, output_size)
        self.rand_augs = rand_augs
        self.sort_polygons_flag = sort_polygons_flag
        self.custom_transforms = custom_transforms

        self.img_exts = img_exts
        self.geo_exts = geo_exts
        self.geo_engine = geo_engine

        # Normalizer (same as your original)
        if normalize_ims:
            self.normalizer = T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            )
        else:
            self.normalizer = None

        # Random augmentations (same behavior as before)
        if self.rand_augs:
            # Keep your previous convention (clip_output depends on dataset name etc.)
            # Here we default to False; you can pass logic via kwargs if needed.
            clip_output = kwargs.get("clip_output", False)
            self.transforms = Augmentations(None, output_size, clip_output=clip_output)
        else:
            self.transforms = None

        # Build paired list: (image_path, geojson_path)
        self.samples = self._build_pairs()

    # -------------------------
    # Pairing logic (stem match)
    # -------------------------
    def _build_pairs(self):
        img_files = []
        for ext in self.img_exts:
            img_files.extend(glob.glob(os.path.join(self.img_dir, f"*{ext}")))
        img_files = sorted(img_files)

        if len(img_files) == 0:
            raise FileNotFoundError(f"No images found in: {self.img_dir}")

        pairs = []
        missing_geo = 0

        for img_path in img_files:
            stem = os.path.splitext(os.path.basename(img_path))[0]
            geo_path = self._find_by_stem(self.geojson_dir, stem, self.geo_exts)

            if geo_path is None:
                missing_geo += 1
                # allow missing geojson: return empty vtx_list/labels
                pairs.append((img_path, None))
            else:
                pairs.append((img_path, geo_path))

        if missing_geo > 0:
            print(f"[WARN] {missing_geo}/{len(img_files)} images have no matched geojson. Will return empty annotations.")

        return pairs

    @staticmethod
    def _find_by_stem(folder: str, stem: str, exts):
        for ext in exts:
            p = os.path.join(folder, stem + ext)
            if os.path.exists(p):
                return p
        # fallback prefix match
        cand = []
        for ext in exts:
            cand.extend(glob.glob(os.path.join(folder, stem + "*" + ext)))
        return cand[0] if cand else None

    # -------------------------
    # Image read + resize
    # -------------------------
    @staticmethod
    def _read_rgb_png(path: str) -> torch.Tensor:
        """
        Return float tensor [C,H,W] in [0,1].
        """
        img = Image.open(path).convert("RGB")
        arr = np.asarray(img).astype(np.float32) / 255.0  # [H,W,3]
        x = torch.from_numpy(arr).permute(2, 0, 1).contiguous()  # [3,H,W]
        return x

    @staticmethod
    def _resize_chw(x: torch.Tensor, out_hw, mode="bilinear") -> torch.Tensor:
        """
        x: [C,H,W]
        out_hw: (H_out, W_out)
        """
        x = x.unsqueeze(0)  # [1,C,H,W]
        x = F.interpolate(
            x, size=out_hw, mode=mode,
            align_corners=False if mode in ["bilinear", "bicubic"] else None
        )
        return x.squeeze(0)

    # -------------------------
    # GeoJSON read + parse
    # -------------------------
    def _read_gdf(self, geo_path: str):
        if geo_path is None or (not os.path.exists(geo_path)):
            return None
        try:
            if self.geo_engine is not None:
                gdf = gpd.read_file(geo_path, engine=self.geo_engine)
            else:
                gdf = gpd.read_file(geo_path)
            if len(gdf) == 0:
                return None
            return gdf
        except Exception as e:
            print(f"[WARN] Failed to read geojson: {geo_path} | {e}")
            return None

    @staticmethod
    def _iter_simple_geoms(geom):
        """
        Yield Polygon or LineString; explode Multi* and GeometryCollection.
        """
        if geom is None or geom.is_empty:
            return

        gtype = geom.geom_type
        if gtype in ("Polygon", "LineString"):
            yield geom
        elif gtype in ("MultiPolygon", "MultiLineString"):
            for g in geom.geoms:
                if g is not None and (not g.is_empty):
                    yield g
        elif gtype == "GeometryCollection":
            for g in geom.geoms:
                yield from LRSAMap._iter_simple_geoms(g)

    @staticmethod
    def _geom_to_xy(geom):
        """
        Convert a Polygon/LineString to Nx2 float32 array.
        - Polygon: use exterior ring coords (drop repeated last point)
        - LineString: use its coords
        """
        if geom.geom_type == "Polygon":
            x, y = geom.exterior.xy
            pts = np.stack([np.asarray(x), np.asarray(y)], axis=1).astype(np.float32)
            # shapely polygons typically repeat the first point at end
            if len(pts) >= 2 and np.allclose(pts[0], pts[-1]):
                pts = pts[:-1]
            return pts
        elif geom.geom_type == "LineString":
            x, y = geom.xy
            pts = np.stack([np.asarray(x), np.asarray(y)], axis=1).astype(np.float32)
            return pts
        else:
            return None
        
    def _load_annotations(self, geo_path: str, scale_x: float, scale_y: float):
        """
        Returns:
          scaled_annotations: list of np.ndarray [N,2] (int32 after rounding)
          seg_labels: list of int
        """
        if geo_path is None:
            return [], []

        gdf = self._read_gdf(geo_path)
        if gdf is None:
            return [], []

        # Determine label source
        has_class_id = "class_id" in gdf.columns
        has_class_name = "class_name" in gdf.columns

        scaled_annotations = []
        seg_labels = []

        for _, row in gdf.iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty:
                continue

            # label
            if has_class_id:
                cid = int(row["class_id"])
            elif has_class_name:
                name2id = getattr(self, "name2id", None)
                if name2id is None:
                    cid = -1
                else:
                    cid = int(name2id.get(str(row["class_name"]), -1))
            else:
                cid = -1

            # (2) 过滤 class_id == 6
            if cid == 6:
                continue

            for g in self._iter_simple_geoms(geom):
                pts = self._geom_to_xy(g)
                if pts is None or pts.shape[0] < 2:
                    continue

                # scale to output size
                pts[:, 0] *= scale_x
                pts[:, 1] *= scale_y

                # (1) 坐标转为整数坐标：缩放后四舍五入，再转 int32
                # 说明：round 比 floor/ceil 更中性；若你想完全“向下取整”，改为 np.floor
                pts = np.rint(pts).astype(np.int32)

                scaled_annotations.append(pts)
                seg_labels.append(cid)

        return scaled_annotations, seg_labels


    # -------------------------
    # Standard Dataset APIs
    # -------------------------
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, geo_path = self.samples[idx]

        # ---- read image ----
        image = self._read_rgb_png(img_path)  # [3,H,W]
        _, H_in, W_in = image.shape

        H_out, W_out = self.output_size[1], self.output_size[0]  # keep your old naming style
        image = self._resize_chw(image, out_hw=(H_out, W_out), mode="bilinear")

        # ---- scale factors (same logic as your COCO version) ----
        # old code: (output_size - 1) / width/height
        scale_x = (self.output_size[0] - 1) / float(W_in)
        scale_y = (self.output_size[1] - 1) / float(H_in)

        # ---- read + scale annotations ----
        scaled_annotations, seg_labels = self._load_annotations(geo_path, scale_x, scale_y)

        # ---- normalize ----
        if self.normalizer is not None:
            image = self.normalizer(image)

        # ---- convert annotations to torch tensor list ----
        scaled_annotations = [torch.tensor(seg, dtype=torch.float32) for seg in scaled_annotations]

        # ---- augs (keep your behavior) ----
        if self.rand_augs and self.transforms is not None and len(scaled_annotations) > 0:
            image, scaled_annotations = self.transforms.get_augmentations(image, scaled_annotations)
            # your old code converts to numpy for sorting path; keep compatible
            scaled_annotations = [x.numpy() for x in scaled_annotations]

        # ---- sort polygons (FIX: keep labels aligned) ----
        if self.sort_polygons_flag and len(scaled_annotations) > 0:
            # sort_polygons expects list[np.ndarray]
            if isinstance(scaled_annotations[0], torch.Tensor):
                poly_list = [p.detach().cpu().numpy() for p in scaled_annotations]
            else:
                poly_list = scaled_annotations

            sorted_polys, sorted_idx = sort_polygons(
                poly_list, return_indices=True, im_dim=self.output_size[0]
            )

            # reorder labels using the same permutation
            seg_labels = [seg_labels[i] for i in sorted_idx]

            scaled_annotations = sorted_polys

        # ---- custom transforms (same signature) ----
        if self.custom_transforms:
            image, scaled_annotations = self.custom_transforms((image, scaled_annotations))

        img_info = {
            "file_name": os.path.basename(img_path),
            "width": int(W_in),
            "height": int(H_in),
            "geojson": os.path.basename(geo_path) if geo_path else None,
        }

        return {
            "image": image,
            "vtx_list": scaled_annotations,
            "labels": torch.tensor(seg_labels, dtype=torch.long),
            "vertices_flat": [],  # Produced in the dataloader
            "img_id": int(idx),   # keep int-like id
            "img_info": img_info,
        }
