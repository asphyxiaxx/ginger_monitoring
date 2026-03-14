import time
import PIL
import cv2
import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPixmap, QImage

import torch
from ultralytics import YOLO
from transformers import DPTImageProcessor, DPTForDepthEstimation
# import keras
# from sklearn.preprocessing import normalize

import multiprocessing
multiprocessing.set_start_method('spawn')  # Ensure the 'spawn' method is used
multiprocessing.freeze_support()

class TargetDetect():
    def __init__(self, model_path_plant=None, model_path_leaf=None):

        # Check if GPU is available
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Using device: {self.device}")

        # Load the model
        if not model_path_plant or not model_path_leaf:
            raise ValueError("Cannot load model from path")
        self.model_plant = YOLO(model_path_plant)
        self.model_plant.to(self.device)
        self.model_leaf = YOLO(model_path_leaf)
        self.model_leaf.to(self.device)

        # Load the DPT model and processor
        self.processor = DPTImageProcessor.from_pretrained("Intel/dpt-large")
        self.model = DPTForDepthEstimation.from_pretrained("Intel/dpt-large").to(self.device)

    def detect_depth(self, image, verbose=True):
        start_time = time.time()
        # Convert BGR image to RGB since DPT model expects an RGB image
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Convert the numpy array (image_rgb) to PIL Image for processing
        image_pil = PIL.Image.fromarray(image_rgb)

        # Prepare image for the DPT model
        inputs = self.processor(images=image_pil, return_tensors="pt").to(self.device)

        # Perform inference to get depth estimation
        with torch.no_grad():
            outputs = self.model(**inputs)
            predicted_depth = outputs.predicted_depth

        # Get the original size of the image
        original_size = image.shape[:2]  # (height, width)

        # Interpolate to the original image size
        prediction = torch.nn.functional.interpolate(
            predicted_depth.unsqueeze(1),
            size=original_size,
            mode="bicubic",
            align_corners=False,
        )

        # Convert to numpy array
        depth_map = prediction.squeeze().cpu().numpy()

        # Normalize and convert depth map to 8-bit image for display
        # depth_map_normalized = (depth_map * 255 / np.max(depth_map)).astype("uint8")
        # depth_image = PIL.Image.fromarray(depth_map_normalized)

        end_time = time.time()
        if verbose:
            print(f"Speed depth detection: {((end_time-start_time) * 1000):.4f} ms")

        return depth_map

    def detect_plants(self, frame, confidence=0.7, overlapThresh=0.3, verbose=True):
        results = self.model_plant.predict(source=frame, conf=confidence, iou=overlapThresh, save=False, stream=False, retina_masks=True, device=self.device, verbose=verbose, cache=False)
        
        plant_data = []

        for result in results:
            for ci, c in enumerate(result):
                bounding_box = c.boxes.xyxy.cpu().numpy().squeeze().astype(np.int32)
                cls_idx = int(c.boxes.cls.tolist().pop())
                confidence = c.boxes.conf.tolist().pop()
                contour = c.masks.xy[0].astype(np.int32).reshape(-1, 1, 2)
                label = self.model_plant.names[cls_idx]

                # # Create contour mask 
                b_mask = np.zeros(frame.shape[:2], np.uint8)

                # Fill the mask in the binary mask
                binary_mask = cv2.fillPoly(b_mask, [contour], 255)

                # Add data to plant_data list
                plant_data.append({
                    'id': ci, 
                    'label': label, 
                    'confidence': confidence, 
                    'bounding_box': bounding_box,
                    'plant_mask': binary_mask,
                    })
                
        return plant_data

    def detect_leafs(self, plant_image, height_pixel_cm, width_pixel_cm, confidence=0.5, overlapThresh=0.3, verbose=True):
        results = self.model_leaf.predict(source=plant_image, conf=confidence, iou=overlapThresh, save=False, stream=True, retina_masks=True, device=self.device, verbose=verbose, cache=False)
        
        leaf_data = []
        for result in results:
            for ci, c in enumerate(result):
                bounding_box = c.boxes.xyxy.cpu().numpy().squeeze().astype(np.int32)
                cls_idx = int(c.boxes.cls.tolist().pop())
                confidence = c.boxes.conf.tolist().pop()
                contour = c.masks.xy[0].astype(np.int32).reshape(-1, 1, 2)
                x1, y1, x2, y2 = bounding_box
                label = self.model_leaf.names[cls_idx]

                # Leaf iamge
                leaf_image = plant_image[y1:y2, x1:x2]

                # Initialize the mask with zeros
                mask = np.zeros(plant_image.shape[:2], dtype=np.uint8)

                # Draw contour on the mask
                binary_mask = cv2.fillPoly(mask, [contour], color=255)

                # Calculate leaf area in cm2
                leaf_area = calculate_area_cm2(binary_mask, height_pixel_cm, width_pixel_cm)

                if label == 'Ginger-Leaf_Healthy':
                    # Add data to plant_data list
                    leaf_data.append({
                        'id': ci, 
                        'label': label.replace("Ginger-Leaf_", ""), 
                        'confidence': confidence, 
                        'bounding_box': bounding_box,
                        'area': leaf_area,
                        'health': 'Healthy',
                        'disease': 'None'
                        })
                    
                else:
                    # Add data to plant_data list
                    leaf_data.append({
                        'id': ci, 
                        'label': label.replace("Ginger-Leaf_", ""), 
                        'confidence': confidence, 
                        'bounding_box': bounding_box,
                        'leaf_image': leaf_image,
                        'area': leaf_area,
                        'health': 'Unhealthy',
                        'disease': label.replace("Ginger-Leaf_", "")
                        })
 
        return leaf_data
    
def preprocess_input(image_data, target_width=None, target_height=None):
    # Convert BGR to RGB for compatibility with Qt
    image = cv2.cvtColor(image_data, cv2.COLOR_BGR2RGB)

    # Extract image dimensions
    height, width, channel = image.shape

    # Calculate bytes per line for QImage creation
    bpl = 3 * width

    # Create QImage from the image
    q_image = QImage(image.data, width, height, bpl, QImage.Format_RGB888)

    # Convert QImage to QPixmap for display on the label
    pixmap = QPixmap.fromImage(q_image)

    if target_width and target_height:
        # Resize the pixmap to fit the label's dimensions while maintaining aspect ratio
        pixmap = pixmap.scaled(target_width, target_height, Qt.KeepAspectRatio)

    return pixmap

def draw_bounding_boxes(image_data, bounding_box_details):
    # Create a copy to avoid modifying the original image
    image_data_copy = image_data.copy()  

    # Calculate the bounding box thickness based on the image size
    height, width = image_data_copy.shape[:2]
    thickness = max(1, int(min(height, width) / 200))  # Adjust the divisor for different thicknesses

    # Calculate text size and adjust the font scale based on the image size
    font_scale = min(height, width) / 600  # Adjust the divisor for different font sizes

    for bounding_box_detail in bounding_box_details:
        x1, y1, x2, y2 = bounding_box_detail['bounding_box']
        cv2.rectangle(image_data_copy, (x1, y1), (x2, y2), (0, 255, 0), thickness)
        cv2.putText(image_data_copy, f"{bounding_box_detail['label']}: {bounding_box_detail['confidence']:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, font_scale , (0, 255, 0), thickness)

    return image_data_copy

def calculate_distance_of_target(depth_map, mask, scale_factor=10):
    # Ensure depth_map is float
    depth_map = depth_map.astype(float)

    # Ensure mask is binary (convert to boolean array if needed)
    mask = mask > 0

    # Apply the mask to the depth map
    masked_depth = np.where(mask, depth_map, np.inf)  # Set background pixels (outside the mask) to infinity

    # Find the minimum value inside the masked region (the closest distance)
    closest_distance = np.min(masked_depth)

    if closest_distance == np.inf:
        return 0
    
    return closest_distance * scale_factor

def calculate_size_of_pixel_in_cm(distance_cm, image_height_pixels, image_width_pixels, sensor_height_mm=24, sensor_width_mm=36, focal_length_mm=15):
    fov_height_rad = 2 * np.arctan(sensor_height_mm/(2*focal_length_mm))
    height_pixel_cm = np.tan( (fov_height_rad) /2) * (distance_cm/image_height_pixels)

    fov_width_cm = 2 * np.arctan(sensor_width_mm/(2*focal_length_mm))
    width_pixel_cm = np.tan( (fov_width_cm) /2) * (distance_cm/image_width_pixels)

    return height_pixel_cm, width_pixel_cm

def calculate_height_cm(mask, height_pixel_cm):
    # Get the topmost and bottommost points of the mask
    y_indices, x_indices = np.where(mask > 0)
    if len(y_indices) == 0:  # Ensure there are mask pixels detected
        return 0
    top_y = np.min(y_indices)
    bottom_y = np.max(y_indices)
    
    # Calculate the pixel height
    height_pixel = bottom_y - top_y

    # Convert pixel height to real-world height
    height_cm = height_pixel * height_pixel_cm

    # print(f"height_pixel = {height_pixel}, height_cm = {height_cm}, ")
    
    return height_cm

def calculate_area_cm2(mask, pixel_height_cm, pixel_width_cm):
    # Compute the area of the segmented object in pixels
    area_pixels = np.sum(mask == 255)

    # Calculate real-world dimensions
    area_cm2 = (pixel_height_cm * pixel_width_cm) * area_pixels

    return area_cm2