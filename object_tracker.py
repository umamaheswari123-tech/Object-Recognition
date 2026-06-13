"""Object tracking module using centroid distance matching"""

import math


class ObjectTracker:
    """Track detected objects across frames using centroid distance."""
    
    def __init__(self, max_distance=50):
        """
        Initialize tracker.
        
        Args:
            max_distance: Maximum distance to match centroids (in pixels)
        """
        self.objects = {}  # {id: (center_x, center_y)}
        self.next_id = 0
        self.max_distance = max_distance

    def update(self, detections):
        """
        Update tracker with new detections.
        
        Args:
            detections: List of [x, y, width, height] bounding boxes
            
        Returns:
            List of (obj_id, bbox, direction, speed) for all tracked objects
        """
        tracked_objects = []
        matched_ids = set()

        # Match each detection to existing objects
        for bbox in detections:
            x, y, w, h = bbox
            center_x = x + w // 2
            center_y = y + h // 2

            # Find closest object
            closest_id = None
            min_distance = self.max_distance

            for obj_id, (prev_x, prev_y) in self.objects.items():
                distance = math.hypot(center_x - prev_x, center_y - prev_y)
                if distance < min_distance:
                    min_distance = distance
                    closest_id = obj_id

            # Update or create object
            if closest_id is not None:
                # Matched with existing object
                prev_x, prev_y = self.objects[closest_id]
                dx = center_x - prev_x
                dy = center_y - prev_y

                direction = self._get_direction(dx, dy)
                speed = math.hypot(dx, dy)

                self.objects[closest_id] = (center_x, center_y)
                matched_ids.add(closest_id)
                tracked_objects.append((closest_id, bbox, direction, speed))
            else:
                # New object detected
                new_id = self.next_id
                self.objects[new_id] = (center_x, center_y)
                matched_ids.add(new_id)  # Add new objects to matched set
                self.next_id += 1
                tracked_objects.append((new_id, bbox, None, 0))

        # Keep only matched objects; remove lost objects
        self.objects = {obj_id: pos for obj_id, pos in self.objects.items() if obj_id in matched_ids}

        return tracked_objects

    @staticmethod
    def _get_direction(dx, dy):
        """Determine movement direction from displacement."""
        if abs(dx) > abs(dy):
            return "RIGHT" if dx > 0 else "LEFT"
        else:
            return "DOWN" if dy > 0 else "UP"