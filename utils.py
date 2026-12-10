# utils.py

import numpy as np
import os
import json
import cv2
from pathlib import Path
from dataclasses import dataclass
import pandas as pd
from PIL import Image
#import gradio as gr
import fitz
from ultralytics import YOLO
from skimage.filters import threshold_otsu, median
from skimage.segmentation import clear_border
from skimage.measure import label, regionprops
from skimage.morphology import closing, square, disk
from scipy.ndimage import binary_dilation, binary_erosion
from typing import  Dict, List, Optional, Tuple
import numpy as np
from dataclasses import dataclass
import torch
import torchvision.transforms as transforms
from models import MultiHeadEfficientNet
import shutil
from reportlab.lib import pagesizes
from reportlab.pdfgen import canvas
from PIL import Image
import gc

# DPI used to rasterize PDF pages to images. Kept as a single constant so the
# value embedded in exported image metadata always matches the actual render.
PDF_RENDER_DPI = 300


import logging
from logging.handlers import RotatingFileHandler
import json as _json_mod

LOG_FILENAME = "pypotterylens.log"


def setup_logging(log_dir: Path) -> logging.Logger:
    """Create the app-wide logger, writing full tracebacks to a rotating
    file so a crash can be diagnosed after the fact even when the app is
    launched with no visible console (e.g. from the suite launcher)."""
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("pypotterylens")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = RotatingFileHandler(
            log_dir / LOG_FILENAME, maxBytes=2_000_000, backupCount=3, encoding="utf-8"
        )
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        logger.addHandler(handler)
    return logger


def describe_error(exc: Exception, action: str) -> str:
    """Turn a raw exception into a short, human-readable sentence for
    non-technical users, describing what was being attempted (`action`)
    instead of leaking the Python-level message. Full details always go
    to the log file via log_error()."""
    text = str(exc)
    lower_text = text.lower()

    if isinstance(exc, FileNotFoundError):
        friendly = f"A required file could not be found while {action}."
    elif isinstance(exc, PermissionError):
        friendly = (
            f"Permission denied while {action}. Check that the file isn't open "
            "in another program and that PyPotteryLens can write to the project folder."
        )
    elif "cuda out of memory" in lower_text or "out of memory" in lower_text:
        friendly = (
            f"The GPU ran out of memory while {action}. Try processing fewer images "
            "at once, or restart the app to free GPU memory."
        )
    elif isinstance(exc, MemoryError):
        friendly = f"The system ran out of memory while {action}."
    elif isinstance(exc, _json_mod.JSONDecodeError):
        friendly = f"A project or data file appears to be corrupted while {action}."
    else:
        friendly = f"Something went wrong while {action} ({type(exc).__name__})."

    return f"{friendly} See {LOG_FILENAME} in the logs folder for technical details."


def log_error(logger: logging.Logger, action: str, exc: Exception) -> None:
    """Record the full traceback for a failure encountered while `action`."""
    logger.exception("Error while %s: %s", action, exc)


@dataclass
class PDFConfig:
    """Configuration for PDF processing"""
    output_dir: Path

@dataclass
class ModelConfig:
    """Configuration for model processing"""
    models_dir: Path
    pred_output_dir: Path
    confidence: float = 0.5
    kernel_size: int = 2
    iterations: int = 10
    diagnostic: bool = False
    ###
    device: str = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

@dataclass
class MaskExtractionConfig:
    """Configuration for mask extraction"""
    pdfimg_output_dir: Path  # Directory containing the original images
    pred_output_dir: Path    # Directory for predictions and output
    min_area_ratio: float = 0.0002 # keep small vessels; raise to drop more noise
    closing_kernel_size: int = 3
    output_suffix: str = "_card"
    mask_suffix: str = "_mask"

@dataclass
class AnnotationConfig:
    """Configuration for annotation processing"""
    pred_output_dir: Path

@dataclass
class TabularConfig:
    """Configuration for tabular processing"""
    pdfimg_output_dir: Path
    pred_output_dir: Path
    max_workers: int = 4  # For parallel processing
    cache_size: int = 32  # For LRU cache

class PDFProcessor:
    """Handles PDF to image conversion using PyMuPDF"""
    
    def __init__(self, config):
        self.config = config

    def process_pdf(self, pdf_path: str, split_pages: bool = False) -> str:
        """
        Convert PDF to images with optional page splitting
        
        Args:
            pdf_path: Path to PDF file
            split_pages: If True, splits each page into left and right halves
        """
        try:
            pdf_file_name = Path(pdf_path).stem
            output_folder = self.config.output_dir / pdf_file_name
            os.makedirs(output_folder, exist_ok=True)
            
            # Open PDF document
            doc = fitz.open(pdf_path)
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                
                # Get the pixel map with a good resolution
                pix = page.get_pixmap(matrix=fitz.Matrix(PDF_RENDER_DPI/72, PDF_RENDER_DPI/72))

                
                # Convert to PIL Image
                img_data = pix.samples
                img = Image.frombytes("RGB", [pix.width, pix.height], img_data)
                
                if split_pages:
                    self._process_split_page(img, pdf_file_name, page_num, output_folder)
                else:
                    self._process_single_page(img, pdf_file_name, page_num, output_folder)
            
            doc.close()
            return f"PDF file {pdf_file_name} has been converted to JPG"
            
        except Exception as e:
            return f"Error processing PDF: {str(e)}"

    def process_pdf_to_folder(self, pdf_path: str, output_folder: str, split_pages: bool = False, project_name: str = None) -> str:
        """
        Convert PDF to images with optional page splitting, saving to specified folder
        
        Args:
            pdf_path: Path to PDF file
            output_folder: Destination folder for images
            split_pages: If True, splits each page into left and right halves
            project_name: Optional project name to use for image naming (defaults to PDF filename)
        """
        try:
            # Use project name if provided, otherwise fall back to PDF filename
            base_name = project_name if project_name else Path(pdf_path).stem
            output_path = Path(output_folder)
            os.makedirs(output_path, exist_ok=True)
            
            # Open PDF document
            doc = fitz.open(pdf_path)
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                
                # Get the pixel map with a good resolution
                pix = page.get_pixmap(matrix=fitz.Matrix(PDF_RENDER_DPI/72, PDF_RENDER_DPI/72))
                
                # Convert to PIL Image
                img_data = pix.samples
                img = Image.frombytes("RGB", [pix.width, pix.height], img_data)
                
                if split_pages:
                    self._process_split_page(img, base_name, page_num, output_path)
                else:
                    self._process_single_page(img, base_name, page_num, output_path)
            
            doc.close()
            return f"PDF file {base_name} has been converted to JPG"
            
        except Exception as e:
            return f"Error processing PDF: {str(e)}"

    def _process_single_page(self, image: Image.Image, pdf_name: str, page_num: int, output_folder: Path):
        """Save a single page as one image"""
        output_image_name = f'{pdf_name}_page_{page_num}.jpg'
        image.save(output_folder / output_image_name, 'JPEG')

    def _process_split_page(self, image: Image.Image, pdf_name: str, page_num: int, output_folder: Path):
        """Split a page into left and right halves and save separately"""
        width, height = image.size
        mid_point = width // 2

        # Split into left and right pages
        left_page = image.crop((0, 0, mid_point, height))
        right_page = image.crop((mid_point, 0, width, height))

        # Save both pages with appropriate numbering
        left_page.save(output_folder / f'{pdf_name}_page_{page_num}a.jpg', 'JPEG')
        right_page.save(output_folder / f'{pdf_name}_page_{page_num}b.jpg', 'JPEG')

        
class ModelProcessor:
    """Handles model application and prediction"""
    
    def __init__(self, config: ModelConfig):
        self.config = config

    def apply_model(self,
                   folder: str,
                   model_name: str,
                   confidence: float,
                   diagnostic: bool,
                   kernel_size: float,
                   iterations: float,
                   excluded_images: list = None) -> str:
        """Apply model to images in folder"""
        try:
            kernel_size = int(kernel_size)
            iterations = int(iterations)
            
            if not folder or not model_name:
                return "Please select both a folder and a model"
            
            # Load model from models directory
            model_path = self.config.models_dir / model_name
            if not model_path.exists():
                return f"Model not found: {model_name}"
            
            model = YOLO(model_path)
            
            # Setup output directory for masks
            output_folder = self.config.pred_output_dir / f"{folder}_mask"
            os.makedirs(output_folder, exist_ok=True)
            
            # Get images from pdf2img_outputs directory
            image_path = self.config.pred_output_dir.parent / "pdf2img_outputs" / folder
            if not image_path.exists():
                return f"Image folder not found: {folder}"
                
            images = os.listdir(image_path)
            
            # Filter out excluded images
            if excluded_images:
                # Extract just the filename from URLs like "/api/image/folder/filename.jpg"
                excluded_filenames = set()
                for url in excluded_images:
                    filename = url.split('/')[-1]  # Get the last part of the URL
                    excluded_filenames.add(filename)
                
                # Filter images list
                original_count = len(images)
                images = [img for img in images if img not in excluded_filenames]
                excluded_count = original_count - len(images)
                print(f"Excluded {excluded_count} images from processing")
            
            if diagnostic:
                images = images[:25]
            
            total = len(images)
            for idx, image_file in enumerate(images, 1):
                print(f"Processing image {idx}/{total}: {image_file}")
                self._process_single_image(
                    image_file,
                    image_path,
                    model,
                    confidence,
                    kernel_size,
                    iterations,
                    output_folder
                )
            
            return f"Model applied successfully to {folder} with confidence={confidence}, kernel={kernel_size}, iterations={iterations}"
        except Exception as e:
            return f"Error applying model: {str(e)}"

    def apply_model_to_project(self,
                               images_path: str,
                               masks_path: str,
                               model_name: str,
                               confidence: float,
                               diagnostic: bool,
                               kernel_size: int = 2,
                               iterations: int = 10,
                               excluded_images: list = None,
                               progress_callback=None,
                               cancel_check=None) -> str:
        """Apply model to images in a project, saving vector polygons to project folder"""
        try:
            images_path = Path(images_path)
            masks_path = Path(masks_path)
            
            if not images_path.exists():
                return f"Images folder not found: {images_path}"
            
            # Load model from models directory
            model_path = self.config.models_dir / model_name
            if not model_path.exists():
                return f"Model not found: {model_name}"
            
            model = YOLO(model_path)
            
            # Setup output directory for masks
            os.makedirs(masks_path, exist_ok=True)
            
            # Get all images (natural sort: image_1, image_2 ... image_10)
            import re as _re
            def _natural_key(s):
                return [int(c) if c.isdigit() else c.lower() for c in _re.split(r'(\d+)', s)]

            image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
            images = sorted(
                [f.name for f in images_path.iterdir()
                 if f.is_file() and f.suffix.lower() in image_extensions],
                key=_natural_key
            )
            
            # Filter out excluded images
            if excluded_images:
                # Extract just the filename from URLs
                excluded_filenames = set()
                for url in excluded_images:
                    filename = url.split('/')[-1]
                    excluded_filenames.add(filename)
                
                original_count = len(images)
                images = [img for img in images if img not in excluded_filenames]
                excluded_count = original_count - len(images)
                print(f"Excluded {excluded_count} images from processing")
            
            if diagnostic:
                images = images[:25]
            
            total = len(images)
            for idx, image_file in enumerate(images, 1):
                if cancel_check and cancel_check():
                    print(f"Processing cancelled by user before image {idx}/{total}")
                    if progress_callback:
                        progress_callback(idx - 1, total, "Processing cancelled by user")
                    return f"Processing cancelled by user ({idx - 1} of {total} images processed)"

                print(f"Processing image {idx}/{total}: {image_file}")
                
                # Call progress callback if provided
                if progress_callback:
                    progress_callback(idx, total, f"Processing {image_file}")
                
                self._process_single_image(
                    image_file,
                    images_path,
                    model,
                    confidence,
                    kernel_size,
                    iterations,
                    masks_path
                )
            
            return f"Model applied successfully: {total} images processed with confidence={confidence}"
        except Exception as e:
            import traceback
            traceback.print_exc()
            return f"Error applying model: {str(e)}"

    def _process_single_image(self,
                            image_file: str,
                            image_path: Path,
                            model: YOLO,
                            confidence: float,
                            kernel_size: int,
                            iterations: int,
                            output_folder: Path) -> None:
        """Process a single image with the model and extract vector polygons"""
        try:
            img = Image.open(image_path / image_file)
            base_name = image_file.rsplit(".", 1)[0]
            results = model.predict(
                img,
                save_crop=False,
                conf=confidence,
                retina_masks=True,
                device=self.config.device
            )[0]
            
            polygons = []
            if results.masks is not None and len(results.masks) > 0:
                for mask_xy in results.masks.xy:
                    if len(mask_xy) < 3:
                        continue
                    pts = np.array(mask_xy, dtype=np.float32).reshape((-1, 1, 2))
                    peri = cv2.arcLength(pts, True)
                    # Adaptive simplification reduces point swarms to clean 12-20 key vertices
                    epsilon = max(3.5, 0.007 * peri)
                    approx = cv2.approxPolyDP(pts, epsilon=epsilon, closed=True)
                    poly = [[round(float(pt[0][0]), 1), round(float(pt[0][1]), 1)] for pt in approx if len(pt) > 0]
                    if len(poly) >= 3:
                        polygons.append(poly)
            
            write_polygons_sidecar(output_folder, base_name, polygons, expansion_px=20)
        except Exception as e:
            print(f"Error processing image {image_file}: {str(e)}")

    #def _process_single_image(self,
    #                        image_file: str,
    #                        image_path: Path,
    #                        model: YOLO,
    #                        confidence: float,
    #                        kernel_size: int,
    #                        iterations: int,
    #                        output_folder: Path) -> None:
    #    """Process a single image with the model"""
    #    try:
    #        img = Image.open(image_path / image_file)
    #        results = model.predict(
    #            img,
    #            save_crop=False,
    #            conf=confidence,
    #            retina_masks=True
    #        )[0]
    #        
    #        if len(results) > 0:
    #            pred_masks = results.masks.data.cpu().numpy()
    #            save_mask(
    #                img,
    #                pred_masks,
    #                image_file.split(".")[0],
    #                output_folder,
    #                kernel_size,
    #                iterations,
    #                export_masks=True
    #            )
    #    except Exception as e:
    #        print(f"Error processing image {image_file}: {str(e)}")



class MaskExtractor:
    """Handles mask extraction using black mask annotations"""
    
    def __init__(self, config: MaskExtractionConfig):
        self.config = config

    def _setup_directories(self, folder: str) -> tuple[Path, str, Path, Path]:
        """Setup and return required directories and image format"""
        img_folder = self.config.pdfimg_output_dir / folder
        img_format = os.listdir(img_folder)[0].split(".")[1]
        mask_folder = self.config.pred_output_dir / f"{folder}_mask"
        output_folder = self.config.pred_output_dir / f"{folder}_card"
        os.makedirs(output_folder, exist_ok=True)
        return img_folder, img_format, mask_folder, output_folder

    #def _process_mask(self, mask_array: np.ndarray) -> np.ndarray:
    #    """Process mask array to get labeled regions"""
    #    thresh = threshold_otsu(mask_array)
    #    bw = closing(mask_array > thresh, square(3))
    #    cleared = clear_border(bw)

    #    return label(cleared)


    def _process_mask(self, image_array: np.ndarray) -> np.ndarray:
        """
        Process PNG with alpha channel to get labeled regions from non-transparent areas.
        """
        # Extract alpha channel (assuming it's the 4th channel)
        if image_array.ndim == 3 and image_array.shape[2] >= 4:
            alpha_channel = image_array[:, :, 3]
        else:
            raise ValueError("Input image doesn't appear to have an alpha channel")
        
        # Create binary mask from alpha channel (non-zero alpha values)
        mask_array = np.where(alpha_channel > 0, 1, 0).astype(np.uint8)
        
        # Only apply Otsu thresholding if we have both foreground and background pixels
        if mask_array.min() < mask_array.max():
            thresh = threshold_otsu(alpha_channel)
            bw = closing(alpha_channel > thresh, square(3))
        else:
            bw = mask_array
        
        # Clear artifacts connected to image border
        cleared = clear_border(bw)
        
        # Label connected regions
        return label(cleared)

    
    def _create_region_mask(self, shape: tuple, region_bbox: tuple, region_mask: np.ndarray) -> np.ndarray:
        """Create full-size mask for a region"""
        minr, minc, maxr, maxc = region_bbox
        mask = np.zeros(shape)
        mask[minr:maxr, minc:maxc] = region_mask
        return mask

    def _expand_mask(self, mask: np.ndarray) -> np.ndarray:
        """Expand mask to match image dimensions"""
        mask_exp = np.expand_dims(mask * 255, axis=-1)
        return np.repeat(mask_exp, 3, axis=-1).astype(np.uint8)


    def _extract_region(self, 
                    region: 'RegionProperties', 
                    mask_array: np.ndarray, 
                    orig_array: np.ndarray, 
                    total_area: int) -> tuple[np.ndarray, tuple] | None:
        """
        Extract region using precise segmentation mask with PIL for image handling
        """
        if region.area < total_area * self.config.min_area_ratio:
            return None

        # Get bounding box coordinates
        minr, minc, maxr, maxc = region.bbox
        
        # Ensure dimensions match before processing
        mask_shape = mask_array.shape[:2]
        orig_shape = orig_array.shape[:2]
        
        if mask_shape != orig_shape:
            # Convert mask array to PIL Image for resizing
            mask_img = Image.fromarray(mask_array)
            # Resize mask to match original image dimensions
            mask_resized = mask_img.resize((orig_array.shape[1], orig_array.shape[0]), 
                                        resample=Image.Resampling.NEAREST)
            # Convert back to numpy array
            mask_array = np.array(mask_resized)
            
            # Recalculate bbox coordinates
            scale_y = orig_shape[0] / mask_shape[0]
            scale_x = orig_shape[1] / mask_shape[1]
            minr = int(minr * scale_y)
            maxr = int(maxr * scale_y)
            minc = int(minc * scale_x)
            maxc = int(maxc * scale_x)
            
            # Convert region mask to PIL Image and resize
            region_mask_img = Image.fromarray(region.image.astype(np.uint8) * 255)
            region_mask_resized = region_mask_img.resize((maxc - minc, maxr - minr), 
                                                        resample=Image.Resampling.NEAREST)
            region_mask = np.array(region_mask_resized) > 0
        else:
            region_mask = region.image

        # Create full-size mask
        full_mask = np.zeros_like(orig_array[:,:,0], dtype=bool)
        full_mask[minr:maxr, minc:maxc] = region_mask
        
        # Expand mask to match image dimensions
        mask_exp = np.expand_dims(full_mask, axis=-1).astype(np.uint8)
        mask_exp = np.repeat(mask_exp, 3, axis=-1)
        
        # Apply mask to original image
        masked_img = np.where(mask_exp == 0, 255, orig_array)
        
        # Crop to bounding box
        cropped = masked_img[minr:maxr, minc:maxc]
        
        return cropped, (minc, minr, maxc, maxr)

    def _save_metadata(self,
                      metadata: list[tuple],
                      annotations: list[tuple],
                      output_folder: Path,
                      px_per_cm_map: dict = None) -> None:
        """Save extraction metadata to CSV files"""
        if not metadata:
            return

        df = pd.DataFrame(metadata, columns=["file", "mask_file"])
        if px_per_cm_map:
            df['px_per_cm'] = df['mask_file'].map(px_per_cm_map).fillna('')
        df.to_csv(output_folder / "mask_info.csv", index=False)
        pd.DataFrame(annotations, columns=["bbox", "mask_file"]).to_csv(
            output_folder / "mask_info_annots.csv", index=False
        )

    def extract_masks(self, drop_folder_review: str, clean_artifacts: bool = True) -> str:
        """Extract masks from images in folder"""
        try:
            # Setup directories
            img_folder, img_format, mask_folder, output_folder = self._setup_directories(drop_folder_review)
            
            metadata = []
            annotations = []

            # Get list of files to process
            mask_files = os.listdir(mask_folder)
            total_files = len(mask_files)
            
            # Process each mask file
            for idx, file in enumerate(mask_files, 1):
                print(f"Processing mask {idx}/{total_files}: {file}")
                
                base_filename = file.split(".")[0].replace("_mask_layer", "")
                
                # Load images
                mask_array = np.array(Image.open(mask_folder / file))
                orig_array = np.array(Image.open(img_folder / f"{base_filename}.{img_format}"))
                
                # Process mask and get labeled regions
                label_image = self._process_mask(mask_array)
                # Pixel area only (mask_array.size counts the 4 RGBA channels,
                # which inflated the min-area cutoff 4x and dropped small vessels)
                total_area = mask_array.shape[0] * mask_array.shape[1]
                
                # Process each region
                for i, region in enumerate(regionprops(label_image)):
                    result = self._extract_region(region, mask_array, orig_array, total_area)
                    if result is None:
                        continue
                        
                    cropped, bbox = result
                    if clean_artifacts:
                        cropped = clean_card_deterministic(cropped)

                    output_filename = f"{base_filename}_mask_layer_{i}.png"
                    
                    # Save cropped image
                    ### add some white space around the cropped image
                    cropped = np.pad(cropped, ((50, 50), (50, 50), (0, 0)), mode='constant', constant_values=255)
                    Image.fromarray(cropped).save(output_folder / output_filename)
                    
                    # Store metadata
                    metadata.append((base_filename, f"{base_filename}_mask_layer_{i}"))
                    annotations.append((bbox, output_filename))

            # Save metadata
            self._save_metadata(metadata, annotations, output_folder)
            
            if metadata:
                return f"Successfully extracted {len(metadata)} masks from '{drop_folder_review}'"
            return "No masks were extracted. Check if masks are properly drawn."

        except Exception as e:
            print(f"Error in mask extraction: {str(e)}")
            import traceback
            traceback.print_exc()
            return f"Error extracting masks: {str(e)}"

    def extract_masks_from_project(self, masks_path: str, cards_path: str, cancel_check=None, default_expansion_px=None, clean_artifacts: bool = True) -> str:
        """Extract cards from masks/polygons in a project.

        ``cancel_check``, if given, is polled once per image; when it
        returns True the loop stops after the current file and metadata is still written.
        ``default_expansion_px``, if given, overrides or falls back for expansion padding.
        ``clean_artifacts``, if True (default), deterministically removes numbers, section profiles,
        and stray fragments from extracted cards.
        """
        try:
            masks_path = Path(masks_path)
            cards_path = Path(cards_path)
            
            if not masks_path.exists():
                return "Masks folder not found"
            
            # Create cards folder
            os.makedirs(cards_path, exist_ok=True)
            
            # Collect unique base image names from masks_path
            base_set = set()
            import re as _re
            def _nat_key(s):
                return [int(c) if c.isdigit() else c.lower() for c in _re.split(r'(\d+)', s)]

            for f in masks_path.iterdir():
                if not f.is_file():
                    continue
                name = f.name
                if name.endswith(POLYGONS_SIDECAR_SUFFIX):
                    base_set.add(name[:-len(POLYGONS_SIDECAR_SUFFIX)])
                elif name.endswith('_mask_layer.png'):
                    base_set.add(name[:-len('_mask_layer.png')])
                elif name.endswith(VESSELS_SIDECAR_SUFFIX):
                    base_set.add(name[:-len(VESSELS_SIDECAR_SUFFIX)])
            
            base_filenames = sorted(list(base_set), key=_nat_key)
            
            if not base_filenames:
                return "No mask files found. Apply a model first."
            
            metadata = []
            annotations = []
            px_per_cm_map = {}  # mask_file_stem → px_per_cm ratio
            seen_hashes = set()  # exact pixel-content hashes, to drop duplicate cards
            duplicate_count = 0

            total_files = len(base_filenames)

            # Process each image
            for idx, base_filename in enumerate(base_filenames, 1):
                if cancel_check and cancel_check():
                    print(f"Extraction cancelled after {idx - 1}/{total_files} images")
                    break

                print(f"Processing mask {idx}/{total_files}: {base_filename}")
                
                # Try to find corresponding original image
                orig_image_path = None
                for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']:
                    candidate = masks_path.parent / 'images' / f"{base_filename}{ext}"
                    if candidate.exists():
                        orig_image_path = candidate
                        break
                
                if not orig_image_path or not orig_image_path.exists():
                    print(f"Warning: Original image not found for {base_filename}")
                    continue
                
                orig_array = np.array(Image.open(orig_image_path))
                
                # Load polygons (vector sidecar or legacy raster converted on the fly)
                poly_data = read_polygons_sidecar(masks_path, base_filename)
                polygons = poly_data.get("polygons", [])
                expansion_px = poly_data.get("expansion_px")
                if default_expansion_px is not None:
                    expansion_px = default_expansion_px
                elif expansion_px is None:
                    expansion_px = 20
                
                scales = read_scale_sidecar(masks_path, base_filename)

                # Process each vessel polygon
                for i, polygon in enumerate(polygons):
                    result = extract_polygon_with_expansion(orig_array, polygon, expansion_px)
                    if result is None:
                        continue

                    cropped, bbox = result

                    # A vessel drawn inside this one has its own card: white it
                    # out here so it doesn't appear twice.
                    cropped = _whiteout_nested_polygons(cropped, bbox, polygon, polygons, expansion_px)

                    # Clean artifacts (numbers, section profiles, stray fragments)
                    if clean_artifacts:
                        cropped = clean_card_deterministic(cropped)

                    # Skip cards that are pixel-identical to one already extracted
                    content_hash = _content_hash(cropped)
                    if content_hash in seen_hashes:
                        duplicate_count += 1
                        continue
                    seen_hashes.add(content_hash)

                    mask_stem = f"{base_filename}_mask_layer_{i}"
                    output_filename = f"{mask_stem}.png"

                    # Save cropped image with 50px white margin
                    cropped = np.pad(cropped, ((50, 50), (50, 50), (0, 0)), mode='constant', constant_values=255)
                    Image.fromarray(cropped).save(cards_path / output_filename)

                    # Store metadata + scale ratio
                    metadata.append((base_filename, mask_stem))
                    annotations.append((bbox, output_filename))
                    cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
                    ratio = _assign_px_per_cm(scales, (cx, cy))
                    if ratio is not None:
                        px_per_cm_map[mask_stem] = ratio

            # Save metadata
            self._save_metadata(metadata, annotations, cards_path, px_per_cm_map)

            if metadata:
                msg = f"Successfully extracted {len(metadata)} cards from project masks"
                if duplicate_count:
                    plural = 's' if duplicate_count != 1 else ''
                    msg += f" ({duplicate_count} exact duplicate{plural} skipped)"
                return msg
            return "No cards were extracted. Check if masks are properly drawn."

        except Exception as e:
            print(f"Error in mask extraction: {str(e)}")
            import traceback
            traceback.print_exc()
            return f"Error extracting masks: {str(e)}"
    
class AnnotationProcessor:
    """Handles annotation processing"""
    
    def __init__(self, config: AnnotationConfig):
        self.config = config

    def save_annotation(self, folder: str, editor_data: Dict, current_image: str) -> bool:
        """Save annotation and return success status"""
        try:
            if not all([folder, editor_data, current_image]):
                return False
                    
            # Fast path for saving
            if 'layers' in editor_data and editor_data['layers']:
                layer = editor_data['layers'][0]
                if layer is not None:
                    # Setup paths
                    file_name = Path(current_image).stem + "_mask_layer"
                    saving_folder = folder + "_mask"
                    saving_path = self.config.pred_output_dir / saving_folder / f"{file_name}.png"
                    
                    # Ensure saving directory exists
                    os.makedirs(self.config.pred_output_dir / saving_folder, exist_ok=True)
                    
                    # Direct save
                    Image.fromarray(layer).save(saving_path)
                    
                    # Force Python garbage collection
                    del layer
                    gc.collect()
                    
                    return True
                    
            return False
            
        except Exception as e:
            print(f"Error saving annotation: {str(e)}")
            return False
        
    def file_selection(self, file_path: str) -> Dict:
        """Select file and prepare image data with performance optimizations"""
        try:
            if not file_path:
                return {"background": None, "layers": [], "composite": None}
                    
            file_path = Path(file_path)
            
            # Prepare mask path
            mask_dir_name = file_path.parent.name + "_mask"
            mask_name = file_path.stem + "_mask_layer.png"
            mask_path = self.config.pred_output_dir / mask_dir_name / mask_name

            # Load and resize original image
            with Image.open(file_path) as img:
                # Resize for preview while maintaining aspect ratio
                img.thumbnail((1200, 1200))
                img_background = np.asarray(img, dtype=np.uint8)
            
            # Check and load mask if exists
            layers = []
            if mask_path.exists():
                with Image.open(mask_path) as mask_img:
                    # Resize mask to match image dimensions
                    mask_img = mask_img.resize(img_background.shape[:2][::-1], Image.Resampling.NEAREST)
                    mask = np.asarray(mask_img, dtype=np.uint8)
                    layers = [mask]
            
            # Force cleanup
            gc.collect()
            
            return {
                "background": img_background,
                "layers": layers,
                "composite": img_background.copy()
            }
            
        except Exception as e:
            print(f"Error in file selection: {str(e)}")
            return {"background": None, "layers": [], "composite": None}

class ImageProcessor:
    """Handles image processing and display"""
    
    def __init__(self, pdfimg_output_dir: Path, pred_output_dir: Path):
        self.pdfimg_output_dir = Path(pdfimg_output_dir)
        self.pred_output_dir = Path(pred_output_dir)

    def return_images(self, folder: str) -> List[str]:
        """Return list of images in folder"""
        if not folder:
            return []
        try:
            return [
                str(self.pdfimg_output_dir / folder / img_name)
                for img_name in os.listdir(self.pdfimg_output_dir / folder)
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg'))
            ]
        except Exception as e:
            print(f"Error loading images: {str(e)}")
            return []
        

class TabularProcessor:
    """Handles tabular data viewing and editing for extracted masks"""
    
    def __init__(self, config: TabularConfig):
        self.pdfimg_output_dir = Path(config.pdfimg_output_dir).resolve()
        self.pred_output_dir = Path(config.pred_output_dir).resolve()
        self._current_file = None

    def get_results_folders(self) -> List[str]:
        """Get list of folders containing results with validation"""
        try:
            folder_list = [f for f in os.listdir(self.pred_output_dir) 
                          if f.endswith('_card') and not f.endswith('transformed_card')]
            
            # Validate each folder contains required files
            valid_folders = []
            for folder in folder_list:
                folder_path = self.pred_output_dir / folder
                if folder_path.is_dir():
                    mask_info = folder_path / "mask_info.csv"
                    mask_info_annots = folder_path / "mask_info_annots.csv"
                    if mask_info.exists() and mask_info_annots.exists():
                        valid_folders.append(folder)
                        print(f"Valid folder found: {folder}")
            
            return valid_folders
            
        except Exception as e:
            print(f"Error in get_results_folders: {str(e)}")
            return []

    def convert_bbox(self, bbox_str: str) -> tuple:
        """Convert bbox string to tuple with error handling"""
        try:
            # Remove parentheses and split
            bbox = bbox_str.strip('()').split(',')
            return tuple(int(float(coord)) for coord in bbox)
        except Exception as e:
            print(f"Error converting bbox {bbox_str}: {str(e)}")
            return (0, 0, 0, 0)

    def create_annotation_tuple(self, df: pd.DataFrame, image_name: str) -> List[tuple]:
        """Create list of annotation tuples with validation"""
        try:
            # Filter dataframe for current image
            df_selected = df[df['image_name'] == image_name].copy()
            
            if df_selected.empty:
                print(f"No annotations found for image {image_name}")
                return []
            
            # Create annotation tuples with error handling
            annotations = []
            for _, row in df_selected.iterrows():
                try:
                    bbox = self.convert_bbox(row['bbox'])
                    mask_id = str(row['ID']).strip()  # Ensure ID is string and clean
                    if all(isinstance(x, (int, float)) for x in bbox):
                        annotations.append((bbox, mask_id))
                except Exception as e:
                    print(f"Error processing annotation row: {str(e)}")
                    continue
                    
            return annotations
            
        except Exception as e:
            print(f"Error creating annotations: {str(e)}")
            return []

    def image_selection(self, folder: str, img_num: int) -> tuple:
        """Select and prepare image and associated data for display"""
        try:
            if not folder:
                return None, img_num, pd.DataFrame()

            # Setup paths
            context = folder.split("_card")[0]
            folder_mask_path = (self.pred_output_dir / f"{context}_mask").resolve()
            folder_img_path = (self.pdfimg_output_dir / context).resolve()
            csv_path = (self.pred_output_dir / folder).resolve()

            print(f"\nProcessing paths:")
            print(f"Mask folder: {folder_mask_path}")
            print(f"Image folder: {folder_img_path}")
            print(f"CSV folder: {csv_path}")

            # Validate paths existence
            if not all(p.exists() for p in [folder_mask_path, folder_img_path, csv_path]):
                print("Missing required folders")
                return None, img_num, pd.DataFrame()

            # Load CSV files
            try:
                mask_info_path = csv_path / "mask_info.csv"
                mask_info_annots_path = csv_path / "mask_info_annots.csv"

                print(f"\nReading CSV files:")
                print(f"mask_info.csv: {mask_info_path}")
                print(f"mask_info_annots.csv: {mask_info_annots_path}")

                if not mask_info_path.exists() or not mask_info_annots_path.exists():
                    print("Required CSV files not found")
                    return None, img_num, pd.DataFrame()

                # Read CSVs with explicit dtypes
                df = pd.read_csv(mask_info_path).fillna('')
                df_annots = pd.read_csv(mask_info_annots_path)
                
                # Clean and prepare annotation data
                df_annots['image_name'] = df_annots['mask_file'].apply(
                    lambda x: x.split('_mask')[0] if isinstance(x, str) else '')
                df_annots['ID'] = df_annots['mask_file'].apply(
                    lambda x: x.split('layer_')[1] if isinstance(x, str) else '')

            except Exception as e:
                print(f"Error reading CSV files: {str(e)}")
                return None, img_num, pd.DataFrame()

            # Get valid images with corresponding masks
            images = []
            for f in os.listdir(folder_img_path):
                if not f.lower().endswith(('.png', '.jpg', '.jpeg')):
                    continue
                    
                mask_file = f.split(".")[0] + "_mask_layer.png"
                if os.path.exists(folder_mask_path / mask_file):
                    images.append(f)

            if not images:
                print("No valid images found")
                return None, img_num, pd.DataFrame()

            # Get current image
            img_num = max(0, min(img_num, len(images) - 1))
            current_image = images[img_num]
            image_base_name = current_image.split(".")[0]
            
            print(f"\nProcessing image: {image_base_name}")
            
            # Store current file
            self._current_file = image_base_name

            # Prepare display data
            df_subset = df[df["file"] == image_base_name].copy()
            
            if df_subset.empty:
                print(f"No data found for image {image_base_name}")
                return None, img_num, pd.DataFrame()

            df_subset["ID"] = df_subset["mask_file"].apply(lambda x: x.split('layer_')[1] if isinstance(x, str) else '')
            
            # Clean up columns
            drop_cols = [col for col in ["mask_file", "file"] if col in df_subset.columns]
            if drop_cols:
                df_subset.drop(columns=drop_cols, inplace=True)
            
            # Reorder columns
            columns_order = ["ID"] + [col for col in df_subset.columns if col != "ID"]
            df_display = df_subset[columns_order]

            # Create image with annotations
            try:
                img_path = folder_img_path / current_image
                if not img_path.exists():
                    print(f"Image file not found: {img_path}")
                    return None, img_num, df_display

                with Image.open(img_path) as img:
                    original_size = img.size  # Save original dimensions
                    img.thumbnail((1200, 1200))
                    scale_x = img.size[0] / original_size[0]
                    scale_y = img.size[1] / original_size[1]
                    image = np.asarray(img, dtype=np.uint8)
                    
                # Get original annotations and scale them
                original_annotations = self.create_annotation_tuple(df_annots, image_base_name)
                scaled_annotations = []
                    
                for bbox, mask_id in original_annotations:
                    scaled_bbox = (
                        int(bbox[0] * scale_x),
                        int(bbox[1] * scale_y),
                        int(bbox[2] * scale_x),
                        int(bbox[3] * scale_y)
                    )
                    scaled_annotations.append((scaled_bbox, mask_id))
                
                return (
                    gr.AnnotatedImage(value=[image, scaled_annotations]), 
                    img_num, 
                    df_display
                )
                
            except Exception as e:
                print(f"Error creating annotated image: {str(e)}")
                return None, img_num, df_display

        except Exception as e:
            print(f"Error in image selection: {str(e)}")
            return None, img_num, pd.DataFrame()

    def save_table(self, table: pd.DataFrame, folder: str) -> None:
        """Save table with robust error handling"""
        try:
            if self._current_file is None:
                print("No file currently selected")
                return

            csv_path = self.pred_output_dir / folder / "mask_info.csv"
            if not csv_path.exists():
                print(f"CSV file not found: {csv_path}")
                return

            # Read existing table
            existing_table = pd.read_csv(csv_path)
            
            # Add back file information
            table = table.copy()
            table['file'] = self._current_file
            table["mask_file"] = table["file"] + "_mask_layer_" + table["ID"]
            
            if "ID" in table.columns:
                table.drop(columns=["ID"], inplace=True)
            
            # Update existing table
            existing_table.set_index("mask_file", inplace=True)
            table.set_index("mask_file", inplace=True)

            # Update values
            for col in table.columns:
                if col not in existing_table.columns:
                    existing_table[col] = pd.NA
                existing_table.loc[table.index, col] = table[col]

            # Clean up and save
            existing_table.reset_index(inplace=True)
            existing_table = existing_table.loc[:, ~existing_table.columns.str.contains('Header')]
            existing_table.to_csv(csv_path, index=False)
            
            print(f"Table saved successfully to {csv_path}")
            
        except Exception as e:
            print(f"Error saving table: {str(e)}")
            
def save_mask(img: Image.Image,
             masks_array: np.ndarray,
             img_name: str = "",
             output_dir: str = ".",
             kernel_size: int = 5,
             num_iterations: int = 10,
             export_masks: bool = False) -> None:
    """Save mask layers for detected objects"""
    output_path = Path(output_dir)
    
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)

    dilated_masks = _process_masks(masks_array, kernel, num_iterations)

    combined_mask = _combine_masks(dilated_masks, kernel)
    
    if export_masks:
        _export_mask(combined_mask, output_path, img_name)

def _process_masks(masks_array: np.ndarray,
                  kernel: np.ndarray,
                  num_iterations: int) -> List[np.ndarray]:
    """Process individual masks"""
    return [
        binary_dilation(mask.copy(), iterations=num_iterations, structure=kernel)
        for mask in masks_array
    ]

def _combine_masks(masks: List[np.ndarray], kernel: np.ndarray) -> np.ndarray:
    """Combine multiple masks into one"""
    combined = np.sum(masks, axis=0)
    ###
    combined = binary_erosion(combined, iterations=2, structure=kernel)
    ###
    return median(combined, footprint=disk(5))

def _export_mask(mask: np.ndarray,
                output_path: Path,
                img_name: str) -> None:
    """Export processed mask"""
    mask_repeated = np.repeat(np.expand_dims(mask * 128, 2), 4, axis=2)
    mask_rgba = Image.fromarray(mask_repeated.astype(np.uint8), mode="RGBA")
    mask_rgba.save(output_path / f"{img_name}_mask_layer.png")


# ---------------------------------------------------------------------------
# Manually drawn vessels (LabelMe-style polygons)
#
# Some draughtsmen draw a vessel INSIDE the section of another vessel. The YOLO
# model is trained on isolated vessels, so it detects only the outer silhouette
# and the inner vessel is lost. During review the operator draws a polygon
# around each missed vessel; on extraction every polygon becomes its own card.
# Polygons are stored as a JSON sidecar next to the mask, in ORIGINAL-image
# coordinates: {"image": base, "polygons": [[[x, y], ...], ...]}.
# ---------------------------------------------------------------------------

POLYGONS_SIDECAR_SUFFIX = "_polygons.json"
VESSELS_SIDECAR_SUFFIX = "_vessels.json"


def write_polygons_sidecar(masks_dir, base_filename: str, polygons: list, expansion_px: int = 20) -> Path:
    """Persist vector polygons for an image as JSON."""
    masks_dir = Path(masks_dir)
    masks_dir.mkdir(parents=True, exist_ok=True)
    sidecar = masks_dir / f"{base_filename}{POLYGONS_SIDECAR_SUFFIX}"
    data = {
        "image": base_filename,
        "polygons": polygons,
        "expansion_px": int(expansion_px)
    }
    with open(sidecar, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return sidecar


def save_polygons(img_name: str, polygons: list, output_folder: Path, expansion_px: int = 20) -> Path:
    """Alias for write_polygons_sidecar"""
    return write_polygons_sidecar(output_folder, img_name, polygons, expansion_px)


def read_polygons_sidecar(masks_dir, base_filename: str) -> dict:
    """Load vector polygons for an image.
    If _polygons.json doesn't exist but legacy _mask_layer.png does, converts on-the-fly."""
    masks_dir = Path(masks_dir)
    sidecar = masks_dir / f"{base_filename}{POLYGONS_SIDECAR_SUFFIX}"
    if sidecar.exists():
        try:
            with open(sidecar, "r", encoding="utf-8") as f:
                data = json.load(f)
                polygons = data.get("polygons", [])
                cleaned_polygons = []
                modified = False
                for poly in polygons:
                    if len(poly) > 25:
                        pts = np.array(poly, dtype=np.float32).reshape((-1, 1, 2))
                        peri = cv2.arcLength(pts, True)
                        approx = cv2.approxPolyDP(pts, max(3.5, 0.007 * peri), True)
                        clean_pts = [[round(float(pt[0][0]), 1), round(float(pt[0][1]), 1)] for pt in approx if len(pt) > 0]
                        if len(clean_pts) >= 3:
                            cleaned_polygons.append(clean_pts)
                            # rewrite only if simplifying changed it, or every read touches the file
                            modified = modified or clean_pts != poly
                        else:
                            cleaned_polygons.append(poly)
                    else:
                        cleaned_polygons.append(poly)
                if modified:
                    write_polygons_sidecar(masks_dir, base_filename, cleaned_polygons, data.get("expansion_px", 20))
                return {
                    "polygons": cleaned_polygons,
                    "expansion_px": data.get("expansion_px", 20)
                }
        except Exception as e:
            print(f"Error reading polygons sidecar for {base_filename}: {e}")

    # Fallback to vessels sidecar if exists
    vessels = read_vessels_sidecar(masks_dir, base_filename)
    
    # Check for legacy raster mask
    raster_mask = masks_dir / f"{base_filename}_mask_layer.png"
    if raster_mask.exists():
        try:
            mask_img = cv2.imread(str(raster_mask), cv2.IMREAD_UNCHANGED)
            polygons = []
            if mask_img is not None:
                if mask_img.ndim == 2:
                    alpha = mask_img
                elif mask_img.shape[2] == 1:
                    alpha = mask_img[:, :, 0]
                elif mask_img.shape[2] >= 4:
                    alpha = mask_img[:, :, 3]
                elif mask_img.shape[2] == 3:
                    alpha = cv2.cvtColor(mask_img, cv2.COLOR_BGR2GRAY)
                else:
                    alpha = mask_img[:, :, 0]
                _, binary = cv2.threshold(alpha, 10, 255, cv2.THRESH_BINARY)
                contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for c in contours:
                    if cv2.contourArea(c) > 100:
                        peri = cv2.arcLength(c, True)
                        approx = cv2.approxPolyDP(c, max(3.5, 0.007 * peri), True)
                        pts = [[round(float(pt[0][0]), 1), round(float(pt[0][1]), 1)] for pt in approx if len(pt) > 0]
                        if len(pts) >= 3:
                            polygons.append(pts)
            if vessels:
                polygons.extend(vessels)
            # Cache converted polygons
            write_polygons_sidecar(masks_dir, base_filename, polygons, expansion_px=20)
            return {"polygons": polygons, "expansion_px": 20}
        except Exception as e:
            print(f"Error converting legacy mask for {base_filename}: {e}")

    if vessels:
        write_polygons_sidecar(masks_dir, base_filename, vessels, expansion_px=20)
        return {"polygons": vessels, "expansion_px": 20}

    return {"polygons": [], "expansion_px": 20}


def write_vessels_sidecar(masks_dir, base_filename: str, polygons: list) -> Path:
    """Persist manually drawn vessel polygons next to the mask as JSON."""
    import json
    masks_dir = Path(masks_dir)
    sidecar = masks_dir / f"{base_filename}{VESSELS_SIDECAR_SUFFIX}"
    if polygons:
        with open(sidecar, "w") as f:
            json.dump({"image": base_filename, "polygons": polygons}, f)
    elif sidecar.exists():
        # No polygons left -> remove the sidecar to keep the folder clean
        sidecar.unlink()
    return sidecar


def read_vessels_sidecar(masks_dir, base_filename: str) -> list:
    """Load manually drawn vessel polygons for an image (empty list if none)."""
    import json
    sidecar = Path(masks_dir) / f"{base_filename}{VESSELS_SIDECAR_SUFFIX}"
    if not sidecar.exists():
        return []
    try:
        with open(sidecar) as f:
            return json.load(f).get("polygons", [])
    except Exception as e:
        print(f"Error reading vessels sidecar for {base_filename}: {e}")
        return []


# ---------------------------------------------------------------------------
# Scale calibration sidecars
# Each image may have N scale-bar measurements stored alongside the mask.
# Schema: {"image": base, "scales": [{"p1":[x,y], "p2":[x,y], "real_cm": 5.0,
#           "zone": null | [x1,y1,x2,y2]}, ...]}
# Coordinates are always in ORIGINAL image resolution.
# At extraction time, each card centroid is matched to the nearest zone; if no
# zone matches, the first scale without a zone acts as a global fallback.
# ---------------------------------------------------------------------------

SCALE_SIDECAR_SUFFIX = "_scale.json"


def write_scale_sidecar(masks_dir, base_filename: str, scales: list) -> Path:
    """Persist scale calibration entries for an image next to the mask as JSON."""
    import json
    masks_dir = Path(masks_dir)
    sidecar = masks_dir / f"{base_filename}{SCALE_SIDECAR_SUFFIX}"
    if scales:
        with open(sidecar, "w") as f:
            json.dump({"image": base_filename, "scales": scales}, f)
    elif sidecar.exists():
        sidecar.unlink()
    return sidecar


def read_scale_sidecar(masks_dir, base_filename: str) -> list:
    """Load scale calibration entries for an image (empty list if none)."""
    import json
    sidecar = Path(masks_dir) / f"{base_filename}{SCALE_SIDECAR_SUFFIX}"
    if not sidecar.exists():
        return []
    try:
        with open(sidecar) as f:
            return json.load(f).get("scales", [])
    except Exception as e:
        print(f"Error reading scale sidecar for {base_filename}: {e}")
        return []


def _assign_px_per_cm(scales: list, centroid: tuple):
    """Return px_per_cm for the card whose bbox centroid is given.

    Zoned scales (zone != None) take priority over the first global
    (zone == None) fallback. When multiple zones match the same centroid,
    the smallest-area zone wins (most specific = most likely intended),
    rather than list order. Returns None if no scales are defined.
    """
    import math

    def px_ratio(s):
        # A user-confirmed calibration (see the "Calibrate Scales" histogram
        # tool) overrides the raw p1/p2/real_cm measurement, which is prone
        # to a few pixels of click imprecision. Rounded to 1 decimal in both
        # branches: that already exceeds what a single-pixel click error can
        # resolve, and it's the precision the UI displays everywhere - a raw
        # float like 19.897597751688817 in the exported CSV is noise, not
        # signal.
        cal = s.get('calibrated_px_per_cm')
        if cal and cal > 0:
            return round(cal, 1)
        dx = s['p2'][0] - s['p1'][0]
        dy = s['p2'][1] - s['p1'][1]
        dist_px = math.hypot(dx, dy)
        real_cm = s.get('real_cm', 0)
        return round(dist_px / real_cm, 1) if real_cm > 0 and dist_px > 0 else None

    cx, cy = centroid
    matches = []
    for s in scales:
        z = s.get('zone')
        if z:
            x1, y1, x2, y2 = z
            if min(x1, x2) <= cx <= max(x1, x2) and min(y1, y2) <= cy <= max(y1, y2):
                area = abs(x2 - x1) * abs(y2 - y1)
                matches.append((area, s))
    if matches:
        matches.sort(key=lambda m: m[0])
        for _, s in matches:
            r = px_ratio(s)
            if r is not None:
                return r
    for s in scales:
        if not s.get('zone'):
            return px_ratio(s)
    return None


def _polygon_area(polygon) -> float:
    """Absolute area of a polygon given as [[x, y], ...]."""
    pts = np.array(polygon, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3:
        return 0.0
    x, y = pts[:, 0], pts[:, 1]
    return abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))) / 2.0


def _whiteout_nested_polygons(cropped: np.ndarray, bbox, polygon: list,
                              all_polygons: list, expansion_px: int = 0) -> np.ndarray:
    """White-out vessels drawn inside this polygon's vessel, since each has its own card.

    ``cropped`` is the card of ``polygon`` before the white margin is added;
    ``bbox`` is ``(x1, y1, x2, y2)`` in ORIGINAL coordinates, with ``(x1, y1)``
    mapping to crop pixel ``(0, 0)``. Another polygon counts as nested when it is
    strictly smaller and its centroid lies inside ``polygon``. Strictly smaller
    matters: two polygons of the same size (a duplicate) must never blank each
    other out. The nested area is grown by ``expansion_px`` so the cleared area
    matches what the nested vessel's own card shows.
    """
    if len(all_polygons) < 2:
        return cropped
    import cv2

    outer = np.array(polygon, dtype=np.float32).reshape(-1, 1, 2)
    outer_area = _polygon_area(polygon)
    x1, y1 = int(bbox[0]), int(bbox[1])
    pad = max(0, int(expansion_px))

    out = None
    for other in all_polygons:
        if other is polygon:
            continue
        pts = np.array(other, dtype=np.float64).reshape(-1, 2)
        if len(pts) < 3 or _polygon_area(other) >= outer_area:
            continue
        cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
        if cv2.pointPolygonTest(outer, (cx, cy), False) < 0:
            continue

        if out is None:
            out = np.ascontiguousarray(cropped).copy()
        h, w = out.shape[:2]
        local = np.array([[int(round(px - x1)), int(round(py - y1))] for px, py in other],
                         dtype=np.int32)
        hole = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(hole, [local], 255)
        if pad > 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
            hole = cv2.dilate(hole, kernel)
        out[hole > 0] = 255

    return cropped if out is None else out


def _content_hash(arr: np.ndarray) -> str:
    """Exact pixel-content hash used to detect duplicate card extractions."""
    import hashlib
    return hashlib.md5(np.ascontiguousarray(arr).tobytes()).hexdigest()


def extract_polygon_with_expansion(orig_array: np.ndarray, polygon: list, expansion_px: int = 0):
    """Crop a polygon from the original image as a card with optional expansion padding.

    Everything outside the (expanded) polygon is whitened, matching extracted cards.
    Returns ``(cropped_rgb, (x1, y1, x2, y2))`` or ``None`` if degenerate.
    """
    pts = np.array(polygon, dtype=np.int32).reshape(-1, 2)
    if len(pts) < 3:
        return None
    x, y, w, h = cv2.boundingRect(pts)
    if w == 0 or h == 0:
        return None

    img_h, img_w = orig_array.shape[:2]
    pad = max(0, int(expansion_px))
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(img_w, x + w + pad)
    y2 = min(img_h, y + h + pad)
    
    crop_w = x2 - x1
    crop_h = y2 - y1
    if crop_w <= 0 or crop_h <= 0:
        return None

    sub_img = orig_array[y1:y2, x1:x2]
    rgb = sub_img[:, :, :3] if sub_img.ndim == 3 else np.repeat(sub_img[:, :, None], 3, axis=2)

    local_pts = pts.copy()
    local_pts[:, 0] -= x1
    local_pts[:, 1] -= y1

    local_mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
    cv2.fillPoly(local_mask, [local_pts], 255)

    if pad > 0:
        ksize = 2 * pad + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        local_mask = cv2.dilate(local_mask, kernel)

    masked = np.where(local_mask[:, :, None] == 0, 255, rgb).astype(np.uint8)
    return masked, (x1, y1, x2, y2)


def extract_polygon_vessel(orig_array: np.ndarray, polygon: list):
    """Crop a polygon from the original image as a card.
    Everything outside the polygon is whitened, matching extracted cards.
    Returns ``(cropped_rgb, (x1, y1, x2, y2))`` or ``None`` if degenerate.
    """
    return extract_polygon_with_expansion(orig_array, polygon, expansion_px=0)


def clean_card_deterministic(card_img: np.ndarray, 
                              ink_thresh: int = 220, 
                              close_radius: int = 25,
                              min_keep_dist: int = 2,
                              erase_margin: int = 10) -> np.ndarray:
    """
    Deterministically cleans extraneous elements (detached inventory numbers,
    section profiles, projection dashes, and fragments of nearby drawings)
    from an extracted card image.
    
    Preserves 100% of the vessel's internal lines, hatching, and stippling dots.
    """
    if card_img is None or card_img.size == 0:
        return card_img

    gray = cv2.cvtColor(card_img, cv2.COLOR_BGR2GRAY) if card_img.ndim == 3 else card_img
    ink = (gray < ink_thresh).astype(np.uint8)
    
    if ink.sum() < 50:
        return card_img
    
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n_labels <= 2:
        return card_img
    
    areas = stats[1:, cv2.CC_STAT_AREA]
    max_idx = 1 + np.argmax(areas)
    
    main_raw = (labels == max_idx).astype(np.uint8)
    total_ink = ink.sum()
    dist_from_main = cv2.distanceTransform(1 - main_raw, cv2.DIST_L2, 5)
    
    vessel_core = main_raw.copy()
    for i in range(1, n_labels):
        if i == max_idx:
            continue
        area = stats[i, cv2.CC_STAT_AREA]
        comp_mask = (labels == i)
        min_d = dist_from_main[comp_mask].min()
        # Significant piece close to main vessel (e.g. handle or elevation half drawn with a slight gap)
        if area > 0.05 * total_ink and min_d < 25:
            vessel_core = cv2.bitwise_or(vessel_core, comp_mask.astype(np.uint8))
    
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_radius + 1, 2 * close_radius + 1))
    closed = cv2.morphologyEx(vessel_core, cv2.MORPH_CLOSE, k)
    
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return card_img
    
    filled_mask = np.zeros_like(gray)
    cv2.drawContours(filled_mask, contours, -1, 255, thickness=-1)
    
    # Also compute the convex hull so open-rim vessels (e.g. U-shaped bowls) protect all inner stippling
    hull = cv2.convexHull(np.vstack(contours))
    hull_mask = np.zeros_like(gray)
    cv2.drawContours(hull_mask, [hull], -1, 255, thickness=-1)
    
    keep_mask = cv2.bitwise_or(filled_mask, hull_mask)
    
    if min_keep_dist > 0:
        kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * min_keep_dist + 1, 2 * min_keep_dist + 1))
        expanded_keep = cv2.dilate(keep_mask, kd)
    else:
        expanded_keep = keep_mask
    
    removal_mask = np.zeros_like(gray)
    removed_count = 0
    for i in range(1, n_labels):
        comp_mask = (labels == i)
        overlap = np.count_nonzero(comp_mask & (expanded_keep > 0))
        comp_area = stats[i, cv2.CC_STAT_AREA]
        
        # If less than 30% of this component falls inside the keep mask, it's outside!
        if overlap < 0.3 * comp_area:
            removal_mask[comp_mask] = 255
            removed_count += 1
    
    if removed_count == 0:
        return card_img
    
    # Dilate removal mask to eliminate anti-aliasing, compression ringing, and paper grain around removed elements
    if erase_margin > 0:
        k_erase = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erase_margin + 1, 2 * erase_margin + 1))
        dilated_removal = cv2.dilate(removal_mask, k_erase)
        dilated_removal[expanded_keep > 0] = 0
    else:
        dilated_removal = removal_mask
    
    cleaned = card_img.copy()
    if cleaned.ndim == 3:
        cleaned[dilated_removal > 0] = [255, 255, 255]
    else:
        cleaned[dilated_removal > 0] = 255
        
    return cleaned


# Update in utils_new.py

@dataclass
class SecondStepConfig:
    """Configuration for second step processing"""
    pred_output_dir: Path
    model_path: Path = Path("models/model_classifier.pth")
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    processed_suffix: str = "_processed"

class SecondStepProcessor:
    def __init__(self, config: SecondStepConfig):
        self.config = config
        self.device = torch.device(config.device)
        self.model = self._load_model()
        self.transforms = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485], std=[0.229])
        ])
        # Add flip options with defaults
        self.auto_flip_vertical = True
        self.auto_flip_horizontal = True

    def _load_model(self) -> Optional[torch.nn.Module]:
        """Load the trained model"""
        try:
            print(f"Attempting to load model from {self.config.model_path}")
            
            if not self.config.model_path.exists():
                print(f"Model file not found at {self.config.model_path}")
                return None
            
            # Create model instance
            model = MultiHeadEfficientNet()
            
            # Load state dict with device mapping
            checkpoint = torch.load(self.config.model_path, map_location=self.device)
            
            # Handle both checkpoint dict and state dict formats
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
                #if 'epoch' in checkpoint:
                #    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
            else:
                model.load_state_dict(checkpoint)
            
            # Move to device and set to eval mode
            model = model.to(self.device)
            model.eval()
            
            print("Model loaded successfully")
            return model
            
        except Exception as e:
            print(f"Error loading model: {str(e)}")
            return None


    def get_transformed_folder_path(self, folder: str) -> Path:
        """Get path to the transformed folder"""
        base_folder = folder.replace("_card", "")
        return self.config.pred_output_dir / f"{base_folder}_transformed_card"

    def get_original_path(self, folder: str, filename: str) -> Path:
        """Get path to original image"""
        return self.config.pred_output_dir / folder / filename

    def get_transformed_path(self, folder: str, filename: str) -> Path:
        """Get path to transformed image"""
        transformed_folder = self.get_transformed_folder_path(folder)
        return transformed_folder / filename

    def set_flip_options(self, flip_vertical: bool, flip_horizontal: bool):
        """Update flip options for model processing"""
        self.auto_flip_vertical = flip_vertical
        self.auto_flip_horizontal = flip_horizontal
        print(f"Updated flip options - vertical: {flip_vertical}, horizontal: {flip_horizontal}")

    def manual_flip(self, folder: str, filename: str, flip_type: str) -> Optional[Image.Image]:
        """Manually flip an image vertically or horizontally"""
        try:
            # Get paths
            transformed_folder = self.get_transformed_folder_path(folder)
            transformed_path = transformed_folder / filename
            
            # Load image from transformed folder if it exists, otherwise from original
            if transformed_path.exists():
                image = Image.open(transformed_path).convert('L')
            else:
                image_path = self.get_original_path(folder, filename)
                image = Image.open(image_path).convert('L')
            
            # Apply the requested flip
            if flip_type == "vertical":
                transformed = image.transpose(Image.FLIP_TOP_BOTTOM)  # For vertical flip (top-down)
            elif flip_type == "horizontal":
                transformed = image.transpose(Image.FLIP_LEFT_RIGHT)  # For horizontal flip (left-right)
            else:
                print(f"Unknown flip type: {flip_type}")
                return None
            
            # Ensure transformed folder exists
            os.makedirs(transformed_folder, exist_ok=True)
            
            # Save the transformed image
            transformed.save(transformed_path)
            
            return transformed
        
           
        except Exception as e:
            print(f"Error in manual flip: {str(e)}")
            return None
        
    def _update_flip_status(self, folder: str, filename: str, flip_type: str):
        """Update the status in results CSV after a manual flip"""
        try:
            results = self.load_results(folder)
            if results.empty:
                return
            
            mask = results['filename'] == filename
            if not any(mask):
                return
            
            # Update position or rotation based on flip type
            if flip_type == "vertical":
                current_position = results.loc[mask, 'position'].iloc[0]
                new_position = "TOP" if current_position == "BOTTOM" else "BOTTOM"
                results.loc[mask, 'position'] = new_position
            elif flip_type == "horizontal":
                current_rotation = results.loc[mask, 'rotation'].iloc[0]
                new_rotation = "RIGHT" if current_rotation == "LEFT" else "LEFT"
                results.loc[mask, 'rotation'] = new_rotation
            
            # Save updated results
            transformed_folder = self.get_transformed_folder_path(folder)
            save_path = transformed_folder / 'classifications.csv'
            results.to_csv(save_path, index=False)
            
        except Exception as e:
            print(f"Error updating flip status: {str(e)}")

    def process_folder(self, folder: str) -> pd.DataFrame:
        """Process all mask images in the folder"""
        try:
            results = []
            source_folder = self.config.pred_output_dir / folder
            transformed_folder = self.get_transformed_folder_path(folder)
            
            # Create transformed folder
            transformed_folder.mkdir(exist_ok=True)
            
            if not source_folder.exists():
                print(f"Source folder not found: {source_folder}")
                return pd.DataFrame()
            
            image_files = [f for f in os.listdir(source_folder) if f.endswith('.png')]
            print(f"Found {len(image_files)} masks to analyze")
            
            for file in image_files:
                try:
                    image_path = source_folder / file
                    print(f"Processing {file}...")
                    
                    type_pred, pos_pred, rot_pred, transformed_image = self.process_image(str(image_path))
                    
                    if all((type_pred, pos_pred, rot_pred)):
                        # Save transformed image
                        transformed_path = transformed_folder / file
                        if transformed_image:
                            transformed_image.save(transformed_path)
                            print(f"Saved transformed image to {transformed_path}")
                        
                        results.append({
                            'filename': file,
                            'type': type_pred,
                            'position': pos_pred,
                            'rotation': rot_pred
                        })
                        print(f"Successfully processed {file}: Type={type_pred}, Pos={pos_pred}, Rot={rot_pred}")
                    
                except Exception as e:
                    print(f"Error processing individual image {file}: {str(e)}")
                    continue
            
            # Create and save results DataFrame
            results_df = pd.DataFrame(results)
            if not results_df.empty:
                save_path = transformed_folder / 'classifications.csv'
                results_df.to_csv(save_path, index=False)
                print(f"Saved results for {len(results_df)} images")
                
            return results_df
            
        except Exception as e:
            print(f"Error in process_folder: {str(e)}")
            return pd.DataFrame()

    def process_image(self, image_path: str) -> tuple[str, str, str, Image.Image]:
        """Process a single image with respect to flip options"""
        try:
            if self.model is None:
                print("Model not loaded")
                return None, None, None, None
                
            image = Image.open(image_path).convert('L')
            image_tensor = self.transforms(image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                pred_type, pred_position, pred_rotation = self.model(image_tensor)
                
            type_label = "ENT" if pred_type.item() < 0.5 else "FRAG"
            position_label = "BOTTOM" if pred_position.item() < 0.5 else "TOP"
            rotation_label = "LEFT" if pred_rotation.item() < 0.5 else "RIGHT"
            
            # Transform image according to enabled flip options and predictions
            transformed = self._transform_image(
                image, 
                position_label if self.auto_flip_vertical else None,
                rotation_label if self.auto_flip_horizontal else None
            )
            
            return type_label, position_label, rotation_label, transformed
            
        except Exception as e:
            print(f"Error processing image {image_path}: {str(e)}")
            return None, None, None, None

    def _transform_image(self, image: Image.Image, position: Optional[str], rotation: Optional[str]) -> Image.Image:
        """Transform image based on position and rotation if enabled"""
        transformed = image.copy()
        
        if position == "BOTTOM":
            transformed = transformed.transpose(Image.FLIP_TOP_BOTTOM)
        if rotation == "LEFT":
            transformed = transformed.transpose(Image.FLIP_LEFT_RIGHT)
            
        return transformed

    def load_results(self, folder: str) -> pd.DataFrame:
        """Load results from the transformed folder"""
        transformed_folder = self.get_transformed_folder_path(folder)
        results_path = transformed_folder / 'classifications.csv'
        
        if results_path.exists():
            return pd.read_csv(results_path)
        return pd.DataFrame()

    def update_result(self, folder: str, filename: str, updates: dict):
        """Update result and transform image if needed"""
        try:
            results = self.load_results(folder)
            if results.empty:
                print("No results found to update")
                return
            
            # Find the row to update
            mask = results['filename'] == filename
            if not any(mask):
                print(f"No entry found for {filename}")
                return
                
            # Update the values
            for key, value in updates.items():
                if key in results.columns:
                    results.loc[mask, key] = value
                    
                    # If position or rotation changed, transform the image
                    if key in ['position', 'rotation']:
                        try:
                            # Load and transform image
                            image_path = self.get_original_path(folder, filename)
                            image = Image.open(image_path).convert('L')
                            
                            row = results[mask].iloc[0]
                            transformed = self._transform_image(
                                image,
                                row['position'],
                                row['rotation']
                            )
                            
                            # Save transformed image
                            transformed_path = self.get_transformed_path(folder, filename)
                            transformed.save(transformed_path)
                            print(f"Saved updated transformed image to {transformed_path}")
                            
                        except Exception as e:
                            print(f"Error updating transformed image: {str(e)}")
            
            # Save updated results
            transformed_folder = self.get_transformed_folder_path(folder)
            save_path = transformed_folder / 'classifications.csv'
            results.to_csv(save_path, index=False)
            print(f"Saved updated results to {save_path}")
            
        except Exception as e:
            print(f"Error updating results: {str(e)}")
            raise e
        

def download_model(url: str = 'https://huggingface.co/lrncrd/PyPotteryLens/resolve/main/BasicModelv8_v01.pt', 
                  dest_path: str = 'models_vision/BasicModelv8_v01.pt') -> bool:
    """Download model file from url to specified path"""
    try:
        import os
        import requests
        from pathlib import Path

        dest_path = Path(dest_path)
        os.makedirs(dest_path.parent, exist_ok=True)
        
        if dest_path.exists():
            print('[✓] Model already exists in models_vision directory')
            return True
            
        print(f'[*] Downloading model from {url}...')
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        block_size = 1024
        downloaded = 0
        
        with open(dest_path, 'wb') as f:
            for data in response.iter_content(block_size):
                downloaded += len(data)
                f.write(data)
                if total_size > 0:
                    percent = int((downloaded / total_size) * 100)
                    print(f'\r[*] Download progress: {percent}% ({downloaded}/{total_size} bytes)', end='')
                    
        print('\n[✓] Model downloaded successfully')
        return True
        
    except Exception as e:
        print(f'\n[!] Error downloading model: {str(e)}')
        return False
    

@dataclass
class ExportConfig:
    """Configuration for final export processing"""
    pred_output_dir: Path
    export_pdf: bool = False
    pdf_page_size: str = 'A4'
    scale_factor: float = 1.0

class ExportProcessor:
    """Handles final export processing with PDF export capability"""
    
    def __init__(self, config: ExportConfig):
        self.config = config
        self.pdf_exporter = None  # Will be initialized when needed

    def export_results(self, folder: str, acronym: str, export_pdf: bool = False, 
                        page_size: str = 'A4', scale_factor: float = 1.0) -> str:
            """
            Export processed images and metadata with optional PDF export
            """
            try:
                # Setup paths
                base_folder = folder.split("_card")[0]
                source_folder = self.config.pred_output_dir / f"{base_folder}_transformed_card"
                export_folder = self.config.pred_output_dir / f"{acronym}"
                
                if not source_folder.exists():
                    return f"Transformed folder not found. Please process images first."

                merged_annotations_path = source_folder / "merged_annotations.csv"
                    
                if not merged_annotations_path.exists():
                    return "Merged annotations file not found. Please merge annotations first."

                try:
                    # Load merged_annotations
                    metadata = pd.read_csv(merged_annotations_path)
                    
                    # Create the export folder
                    os.makedirs(export_folder, exist_ok=True)

                    # Create new sequential IDs and track exported image paths
                    image_data = []  # List to store (path, new_id) tuples
                    metadata['new_id'] = [f"{acronym}_{i+1}" for i in range(len(metadata))]
                    metadata.set_index('new_id', inplace=True)
                    
                    # Copy transformed images with new names
                    copied_count = 0
                    for idx, row in metadata.iterrows():
                        try:
                            source_image = source_folder / f"{row['filename']}.png"
                            if source_image.exists():
                                dest_image = export_folder / f"{idx}.png"
                                shutil.copy2(source_image, dest_image)
                                image_data.append((str(dest_image), idx))  # Store path and new_id
                                copied_count += 1
                        except Exception as e:
                            print(f"Error copying image {idx}: {str(e)}")
                            continue

                    # Clean up and save metadata
                    metadata = metadata.drop('filename', axis=1, errors='ignore')
                    metadata.to_csv(export_folder / f"{acronym}_metadata.csv")
                    
                    # Generate PDF if requested
                    pdf_message = ""
                    if export_pdf and image_data:
                        pdf_path = export_folder / f"{acronym}_catalog.pdf"
                        pdf_exporter = PDFExporter(
                            page_size=page_size,
                            scale_factor=scale_factor
                        )
                        if pdf_exporter.generate_pdf(str(pdf_path), image_data):
                            pdf_message = f" PDF catalog generated at {pdf_path}."
                        else:
                            pdf_message = " Warning: PDF generation failed."

                    if copied_count == 0:
                        return "Warning: No images were exported."
                        
                    return (f"Export complete: {copied_count} images exported to {export_folder} "
                        f"with prefix '{acronym}_'.{pdf_message}")
                    
                except Exception as e:
                    print(f"Detailed error: {str(e)}")
                    return f"Error processing data: {str(e)}"
                
            except Exception as e:
                print(f"Export error: {str(e)}")
                return f"Error during export: {str(e)}"
        


from typing import List, Dict, Tuple
from PIL import Image
from reportlab.lib import pagesizes
from reportlab.pdfgen import canvas
import numpy as np

class LayoutNode:
    """Tree node representing available space in the layout"""
    def __init__(self, x: float, y: float, width: float, height: float):
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.used = False
        self.down = None
        self.right = None
        self.image_info = None

    def fits(self, width: float, height: float) -> bool:
        """Check if an image fits in this node"""
        return (not self.used and 
                width <= self.width and 
                height <= self.height)

class PDFLayoutOptimizer:
    """Optimizes PDF layout using binary tree bin packing algorithm"""
    
    def __init__(self, page_width: float, page_height: float, margin: float = 50):
        self.page_width = page_width - (2 * margin)
        self.page_height = page_height - (2 * margin)
        self.margin = margin
        self.min_padding = 10  # Minimum padding between images
        self.label_height = 20  # Height reserved for labels

    def find_node(self, root: LayoutNode, width: float, height: float) -> LayoutNode:
        """Find a node that can accommodate the given dimensions"""
        if not root:
            return None
            
        if root.used:
            # Try finding space in existing splits
            node = self.find_node(root.right, width, height)
            if not node:
                node = self.find_node(root.down, width, height)
            return node
            
        elif root.fits(width, height):
            return root
            
        return None

    def split_node(self, node: LayoutNode, width: float, height: float) -> None:
        """Split a node to accommodate an image and create remaining space"""
        node.used = True
        
        # Create space below current image
        node.down = LayoutNode(
            node.x,
            node.y + height + self.min_padding,
            node.width,
            node.height - height - self.min_padding
        )
        
        # Create space to the right of current image
        node.right = LayoutNode(
            node.x + width + self.min_padding,
            node.y,
            node.width - width - self.min_padding,
            height
        )

    def optimize_page_layout(self, images: List[Dict]) -> List[List[Dict]]:
        """Optimize layout across multiple pages using bin packing"""
        pages = []
        current_images = images.copy()
        
        while current_images:
            # Initialize new page
            root = LayoutNode(self.margin, self.margin, self.page_width, self.page_height)
            page_layout = []
            remaining_images = []
            
            for img in current_images:
                # Account for label height in total height
                total_height = img['height'] + self.label_height + self.min_padding
                
                # Find space for image
                node = self.find_node(root, img['width'], total_height)
                
                if node:
                    # Place image and split remaining space
                    self.split_node(node, img['width'], total_height)
                    node.image_info = {
                        'path': img['path'],
                        'new_id': img['new_id'],
                        'x': node.x,
                        'y': node.y,
                        'width': img['width'],
                        'height': img['height'],
                        'label_y': node.y + img['height'] + 5
                    }
                    page_layout.append(node.image_info)
                else:
                    remaining_images.append(img)
            
            pages.append(page_layout)
            current_images = remaining_images
            
        return pages

    def pack_images(self, image_paths: List[tuple], scale_factor: float = 1.0) -> List[List[Dict]]:
        """Process images and optimize their layout"""
        # Get image dimensions and create scaled info
        ######
        px_to_pt = 72.0 / 300
        ###### 
        image_info = []
        
        for img_path, new_id in image_paths:
            with Image.open(img_path) as img:
                w, h = img.size


                ############
                # Convert pixel dimensions to PDF points
                w = w * px_to_pt
                h = h * px_to_pt
                ###########


                # Scale dimensions
                scaled_w = w * scale_factor
                scaled_h = h * scale_factor

                
                # Ensure scaled image fits on page
                if scaled_w > self.page_width:
                    scale = self.page_width / scaled_w
                    scaled_w *= scale
                    scaled_h *= scale
                
                if scaled_h > (self.page_height - self.label_height):
                    scale = (self.page_height - self.label_height) / scaled_h
                    scaled_w *= scale
                    scaled_h *= scale
                
                image_info.append({
                    'path': img_path,
                    'new_id': new_id,
                    'width': scaled_w,
                    'height': scaled_h,
                    'area': scaled_w * scaled_h
                })
        
        # Sort images by area for better packing
        image_info.sort(key=lambda x: x['area'], reverse=True)
        
        # Optimize layout
        return self.optimize_page_layout(image_info)

class PDFExporter:
    """Handles PDF generation with optimized layout"""
    
    PAGE_SIZES = {
        'A4': pagesizes.A4,
        'A3': pagesizes.A3,
        'A5': pagesizes.A5,
        'LETTER': pagesizes.LETTER,
        'LEGAL': pagesizes.LEGAL
    }
    
    def __init__(self, page_size: str = 'A4', margin: int = 50, scale_factor: float = 1.0):

        self.page_size = self.PAGE_SIZES.get(page_size, pagesizes.A4)
        self.margin = margin
        self.scale_factor = scale_factor
        self.optimizer = PDFLayoutOptimizer(
            page_width=self.page_size[0],
            page_height=self.page_size[1],
            margin=margin
        )
        
      

    def generate_pdf(self, output_path: str, image_data: List[tuple]) -> bool:
        """Generate PDF with optimized image layout"""
        try:
            # Create PDF canvas
            c = canvas.Canvas(output_path, pagesize=self.page_size)
            
            # Set up font for labels
            c.setFont("Helvetica", 10)
            
            # Get optimized layout
            pages = self.optimizer.pack_images(image_data, self.scale_factor)
            
            # Generate each page
            for page in pages:
                for img_info in page:
                    # Draw image
                    c.drawImage(
                        img_info['path'],
                        img_info['x'],
                        img_info['y'],
                        width=img_info['width'],
                        height=img_info['height'],
                        preserveAspectRatio=True
                    )
                    
                    # Draw centered label
                    text = img_info['new_id']
                    text_width = c.stringWidth(text, "Helvetica", 10)
                    center_x = img_info['x'] + (img_info['width'] / 2) - (text_width / 2)
                    
                    c.drawString(
                        center_x,
                        img_info['label_y'],
                        text
                    )
                
                c.showPage()
            
            c.save()
            return True
            
        except Exception as e:
            print(f"Error generating PDF: {str(e)}")
            return False