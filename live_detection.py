import cv2
import numpy as np
import tensorflow as tf
from utils import get_class_labels

# Configuration
MODEL_PATH = 'sign_language_model.h5'
ROI_SIZE = 300  # Size of the square region of interest (medium size)
ROI_X, ROI_Y = 100, 100  # Top-left corner of the ROI

def main():
    # Load model
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Make sure you have run 'train_model.py' to generate the model file.")
        return

    # Get class labels
    labels = get_class_labels()  # Maps indices 0-24 to letters
    # Note: Need to ensure this mapping matches the training one.
    # The training uses LabelBinarizer which sorts unique labels.
    # Since we don't have the LabelBinarizer object saved, we rely on the sorted order of classes present in training.
    # In Sign MNIST, classes are usually consistent. 
    # To be safe, we'll print the prediction index and the assumed letter.

    # Note: Need to verify if 'Note.txt' needs a new line start
    with open('Note.txt', 'a') as f:
        f.write('\n\n--- New Session ---\n')
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Cannot open camera")
        return

    print("Starting video stream. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Can't receive frame (stream end?). Exiting ...")
            break

        # Flip the frame for a mirror effect
        frame = cv2.flip(frame, 1)
        
        # Define ROI (Region of Interest)
        # This is the "medium" range box where the user should place their hand
        # Coordinates: (x, y) to (x+size, y+size)
        roi_top = ROI_Y
        roi_bottom = ROI_Y + ROI_SIZE
        roi_left = ROI_X
        roi_right = ROI_X + ROI_SIZE
        
        # Extract the ROI
        roi = frame[roi_top:roi_bottom, roi_left:roi_right]
        
        # Preprocessing for the model
        # 1. Convert to grayscale
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        
        # Apply CLAHE to improve contrast (helps with lighting)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray_roi = clahe.apply(gray_roi)
        
        # 2. Resize to 28x28 (model input size)
        resized_roi = cv2.resize(gray_roi, (28, 28))
        
        # 3. Normalize and reshape
        processed_roi = resized_roi.astype('float32') / 255.0
        processed_roi = processed_roi.reshape(1, 28, 28, 1)
        
        # Prediction
        prediction = model.predict(processed_roi, verbose=0)
        predicted_class_index = np.argmax(prediction)
        confidence = prediction[0][predicted_class_index]
        
        # Get the letter
        # Note: If our labels dict is correct. If the training classes skipped some numbers (like 9=J), 
        # the model's index 9 might actually point to the 10th class present (which corresponds to K=10).
        # We need to map the model's output index (0..23) to the actual letter.
        # This is a bit tricky without the encoder. 
        # Standard approach: The LabelBinarizer maps sorted unique labels to 0..N.
        # So 0->0(A), 1->1(B)... 8->8(I), 9->10(K).
        # We'll implement a safe mapping.
        
        # Standard Sign MNIST classes (0-25, excluding 9 and 25)
        # 0,1,2,3,4,5,6,7,8,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24
        # Total 24 classes.
        sorted_labels = [0,1,2,3,4,5,6,7,8,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24]
        
        if predicted_class_index < len(sorted_labels):
            algo_label_index = sorted_labels[predicted_class_index]
            predicted_letter = labels.get(algo_label_index, '?')
        else:
            predicted_letter = "?"

        # Visualization
        # Draw the ROI box on the main frame
        cv2.rectangle(frame, (roi_left, roi_top), (roi_right, roi_bottom), (0, 255, 0), 2)
        
        # Display prediction text
        text = f"Pred: {predicted_letter} ({confidence:.2f})"
        cv2.putText(frame, text, (roi_left, roi_top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Optional: Display the processed input (for debugging)
        # cv2.imshow('ROI', resized_roi)

        cv2.imshow('Sign Language Detection', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Save the prediction to Note.txt
            if predicted_letter != '?':
                with open('Note.txt', 'a') as f:
                    f.write(predicted_letter + ' ')
                print(f"Saved '{predicted_letter}' to Note.txt")
                
                # Visual feedback
                cv2.putText(frame, "Saved!", (roi_left, roi_bottom + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.imshow('Sign Language Detection', frame)
                cv2.waitKey(200)  # Short pause to show the message

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
