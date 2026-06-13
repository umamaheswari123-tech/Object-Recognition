"""
Object Recognition & Movement Tracking System
Detects and tracks 80 different objects using YOLOv3-Tiny in real-time webcam feed.
Press ESC to exit.
"""

import cv2
import argparse
import os
from object_tracker import ObjectTracker
from utils import draw_detection


def main():
    # Parse arguments
    parser = argparse.ArgumentParser(description="Real-time Object Detection & Tracking")
    parser.add_argument('--cfg', default='yolov3-tiny.cfg', help='YOLOv3 config file')
    parser.add_argument('--weights', default='yolov3-tiny.weights', help='YOLOv3 weights file')
    parser.add_argument('--names', default='coco.names', help='Class names file (80 COCO objects)')
    parser.add_argument('--conf', type=float, default=0.4, help='Confidence threshold (0.0-1.0)')
    parser.add_argument('--nms', type=float, default=0.4, help='NMS suppression threshold')
    parser.add_argument('--track-dist', type=int, default=50, help='Max distance to track movement (pixels)')
    parser.add_argument('--source', default='0', help='Video source (0=webcam or video file path)')
    parser.add_argument('--size', type=int, default=800, help='Resize frame width')
    args = parser.parse_args()

    # Verify required files exist
    required_files = [args.cfg, args.weights, args.names]
    for file_path in required_files:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"ERROR: Required file '{file_path}' not found!")

    # Load YOLOv3 network
    print(f"Loading YOLOv3 network from {args.weights}...")
    net = cv2.dnn.readNetFromDarknet(args.cfg, args.weights)
    layer_names = net.getLayerNames()
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]

    # Load class names (80 COCO objects)
    with open(args.names, 'r') as f:
        classes = [line.strip() for line in f.readlines()]
    
    print(f"Loaded {len(classes)} object classes from COCO dataset")
    print(f"Confidence threshold: {args.conf}")
    print("Starting detection... Press ESC to exit\n")

    # Initialize tracker and video capture
    tracker = ObjectTracker()
    video_source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        raise RuntimeError("ERROR: Cannot open video source")

    # Main detection loop
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        height, width = frame.shape[:2]

        # Resize frame for faster processing
        aspect_ratio = width / height
        new_width = args.size
        new_height = int(new_width / aspect_ratio)
        frame = cv2.resize(frame, (new_width, new_height))
        height, width = frame.shape[:2]

        # Create blob for neural network
        blob = cv2.dnn.blobFromImage(frame, 1/255.0, (416, 416), swapRB=True, crop=False)
        net.setInput(blob)
        detections = net.forward(output_layers)

        # Parse detections
        boxes = []
        confidences = []
        class_ids = []

        for detection_layer in detections:
            for detection in detection_layer:
                scores = detection[5:]
                class_id = scores.argmax()
                confidence = scores[class_id]

                if confidence >= args.conf:
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    box_width = int(detection[2] * width)
                    box_height = int(detection[3] * height)
                    x = int(center_x - box_width / 2)
                    y = int(center_y - box_height / 2)

                    boxes.append([x, y, box_width, box_height])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)

        # Apply Non-Maximum Suppression (NMS)
        nms_indices = cv2.dnn.NMSBoxes(boxes, confidences, args.conf, args.nms)

        # Filter and track detections
        filtered_boxes = []
        filtered_classes = []
        if len(nms_indices) > 0:
            for idx in nms_indices.flatten():
                filtered_boxes.append(boxes[idx])
                filtered_classes.append(class_ids[idx])

        # Update tracker with new detections
        tracked_objects = tracker.update(filtered_boxes)

        # Draw detections on frame
        for obj_idx, (obj_id, bbox, direction, speed) in enumerate(tracked_objects):
            class_name = classes[filtered_classes[obj_idx]] if obj_idx < len(filtered_classes) else "Unknown"
            draw_detection(frame, obj_id, class_name, bbox, direction, speed)

        # Display frame
        cv2.imshow("Object Detection & Tracking - Press ESC to Exit", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC key
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print(f"\nProcessed {frame_count} frames. Detection complete.")


if __name__ == '__main__':
    main()