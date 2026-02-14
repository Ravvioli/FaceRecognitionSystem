"""Main application - webcam face recognition with whitelist approval."""

import cv2
import config
from face_recognition import FaceRecognizer
from whitelist_manager import WhitelistManager


def draw_result(frame, bbox, is_approved, name, distance):
    """Draw bounding box and label on frame."""
    x1, y1, x2, y2 = bbox
    
    # Colors: Green for approved, Red for unknown
    color = (0, 255, 0) if is_approved else (0, 0, 255)
    
    # Draw bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    
    # Prepare label
    if is_approved:
        label = f"APPROVED: {name}"
    else:
        label = "UNKNOWN"
    
    # Draw label background
    label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
    cv2.rectangle(frame, (x1, y1 - 25), (x1 + label_size[0] + 10, y1), color, -1)
    
    # Draw text
    cv2.putText(frame, label, (x1 + 5, y1 - 8), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    # Draw distance score below box
    dist_text = f"dist: {distance:.2f}"
    cv2.putText(frame, dist_text, (x1, y2 + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


def main():
    """Main application loop."""
    print("=" * 50)
    print("Face Recognition - Whitelist Approval System")
    print("=" * 50)
    print()
    
    # Initialize face recognition
    recognizer = FaceRecognizer()
    whitelist = WhitelistManager(recognizer)
    
    if not whitelist.whitelist:
        print()
        print("! No faces in whitelist !")
        print(f"Add images to '{config.WHITELIST_FOLDER}/' folder")
        print("Use format: personname.jpg")
        print()
    
    # Open webcam
    print(f"Opening camera {config.CAMERA_INDEX}...")
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    
    if not cap.isOpened():
        print("Error: Could not open camera!")
        return
    
    print("Camera opened. Press 'q' to quit.")
    print()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame")
            break
        
        # Detect faces
        faces = recognizer.detect_faces(frame)
        
        # Check each face against whitelist
        for face in faces:
            is_approved, name, distance = whitelist.check_face(face['embedding'])
            draw_result(frame, face['bbox'], is_approved, name, distance)
        
        # Show frame
        cv2.imshow("Face Recognition", frame)
        
        # Check for quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("Done!")


if __name__ == "__main__":
    main()
