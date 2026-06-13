"""Utility functions for visualization"""

import cv2


def draw_detection(frame, obj_id, class_name, bbox, direction, speed):
    """
    Draw bounding box and detection information on frame.
    
    Args:
        frame: Input frame to draw on
        obj_id: Unique object ID for tracking
        class_name: Detected object class name
        bbox: Bounding box [x, y, width, height]
        direction: Movement direction (Up, Down, Left, Right, None)
        speed: Movement speed in pixels
    """
    x, y, w, h = bbox
    
    # Colors (BGR format)
    box_color = (0, 255, 0)  # Green
    text_bg_color = (0, 255, 0)  # Green
    text_color = (0, 0, 0)  # Black for contrast
    thickness = 2
    
    # Draw bounding box
    cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, thickness)
    
    # Build label text with movement info
    if direction and speed > 1:  # Only show movement if speed > 1 pixel/frame (not noise)
        label = f"ID:{obj_id} | {class_name} | Moving {direction} ({speed:.1f}px)"
    else:
        label = f"ID:{obj_id} | {class_name} | Stationary"
    
    # Get text size for background
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    font_thickness = 1
    text_size = cv2.getTextSize(label, font, font_scale, font_thickness)[0]
    
    # Draw text background
    cv2.rectangle(frame, (x, y - 28), (x + text_size[0] + 8, y), text_bg_color, -1)
    
    # Draw text
    cv2.putText(frame, label, (x + 4, y - 8), font, font_scale, text_color, font_thickness)