"""
Image Resizer Module
Resizes images in a folder to a specified target size
"""

import os
import cv2


def resize_images(input_folder, output_folder, target_size=(128, 128)):
    """
    Resize all PNG images in the input folder to the target size.
    
    Parameters:
    - input_folder (str): Path to the input folder containing images
    - output_folder (str): Path to the output folder to save resized images
    - target_size (tuple): Target size (width, height) for resizing
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    image_files = [file for file in os.listdir(input_folder) 
                   if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
    
    for image_file in image_files:
        input_path = os.path.join(input_folder, image_file)
        output_path = os.path.join(output_folder, image_file)
        
        # Read image
        image = cv2.imread(input_path)
        
        if image is None:
            print(f"Failed to read: {input_path}")
            continue
        
        # Resize image
        resized_image = cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
        
        # Save resized image
        cv2.imwrite(output_path, resized_image)
        print(f"Resized and saved: {output_path}")
    
    print(f"Total {len(image_files)} images resized and saved to {output_folder}")


if __name__ == "__main__":
    # Test code
    input_folder = "test_images"
    output_folder = "test_images_resized"
    target_size = (128, 128)
    
    if os.path.exists(input_folder):
        resize_images(input_folder, output_folder, target_size)
    else:
        print(f"Test folder '{input_folder}' not found.")



