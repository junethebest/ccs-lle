import os
import shutil
from pathlib import Path

def copy_image_triples(input_txt, original_prefix, new_prefix, output_txt, overwrite=False):
    """
    Copy triple image sets from text file, maintaining relative folder structure by replacing prefix
    
    Parameters:
        input_txt: Path to input text file with three image paths per line
        original_prefix: Original base path prefix to be replaced
        new_prefix: New base path prefix for the copied files
        output_txt: Path for the generated output text file
        overwrite: Whether to overwrite existing files (default: False)
    """
    # Create new root directory if it doesn't exist
    Path(new_prefix).mkdir(parents=True, exist_ok=True)
    
    # Track processing results
    success_count = 0
    fail_count = 0
    fail_log = []
    
    # Read input text file
    with open(input_txt, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # Process each line of image triples
    with open(output_txt, 'w', encoding='utf-8') as out_f:
        for line_idx, line in enumerate(lines, 1):
            line = line.strip()
            if not line:  # Skip empty lines
                continue
            
            # Split image paths (assuming space-separated)
            img_paths = line.split()
            if len(img_paths) != 3:
                fail_msg = f"Line {line_idx} format error: expected 3 image paths, got: {len(img_paths)}"
                fail_log.append(fail_msg)
                fail_count += 1
                continue
            img1_path, img2_path, img3_path = img_paths
            
            # Verify all images exist
            missing = []
            if not os.path.exists(img1_path):
                missing.append(f"image 1: {img1_path}")
            if not os.path.exists(img2_path):
                missing.append(f"image 2: {img2_path}")
            if not os.path.exists(img3_path):
                missing.append(f"image 3: {img3_path}")
            
            if missing:
                fail_msg = f"Line {line_idx} missing files: {', '.join(missing)}"
                fail_log.append(fail_msg)
                fail_count += 1
                continue
            
            # Verify all paths share the same original prefix
            if not (img1_path.startswith(original_prefix) and 
                    img2_path.startswith(original_prefix) and 
                    img3_path.startswith(original_prefix)):
                fail_msg = f"Line {line_idx} paths don't share original prefix: {original_prefix}"
                fail_log.append(fail_msg)
                fail_count += 1
                continue
            
            # Calculate new paths by replacing prefix
            new_img1_path = img1_path.replace(original_prefix, new_prefix, 1)
            new_img2_path = img2_path.replace(original_prefix, new_prefix, 1)
            new_img3_path = img3_path.replace(original_prefix, new_prefix, 1)
            
            # Create necessary directories for new paths
            for new_path in [new_img1_path, new_img2_path, new_img3_path]:
                Path(os.path.dirname(new_path)).mkdir(parents=True, exist_ok=True)
            
            # Copy images with overwrite check
            copy_failed = False
            new_paths = []
            
            for orig_path, new_path in [(img1_path, new_img1_path), 
                                       (img2_path, new_img2_path), 
                                       (img3_path, new_img3_path)]:
                if os.path.exists(new_path) and not overwrite:
                    fail_msg = f"Line {line_idx} file already exists, skipping: {new_path}"
                    fail_log.append(fail_msg)
                    copy_failed = True
                    break
                
                try:
                    shutil.copy2(orig_path, new_path)  # Preserve metadata
                    new_paths.append(new_path)
                except Exception as e:
                    fail_msg = f"Line {line_idx} failed to copy {orig_path}: {str(e)}"
                    fail_log.append(fail_msg)
                    copy_failed = True
                    break
            
            if copy_failed:
                fail_count += 1
                continue
            
            # Write new paths to output file
            out_f.write(f"{new_img1_path} {new_img2_path} {new_img3_path}\n")
            success_count += 1
            print(f"Processed {line_idx}/{len(lines)}: {os.path.dirname(new_img1_path)}")
    
    # Print processing summary
    print("\n===== Processing Complete =====")
    print(f"Successfully copied image triples: {success_count}")
    print(f"Failed image triples: {fail_count}")
    if fail_log:
        log_path = os.path.join(new_prefix, "copy_fail_log.txt")
        with open(log_path, 'w', encoding='utf-8') as log_f:
            for msg in fail_log:
                log_f.write(msg + "\n")
        print(f"Failure details saved to: {log_path}")


# Usage example
if __name__ == "__main__":
    # Configure paths (modify these according to your needs)
    INPUT_TXT = "/gpy/update/testimageList-14-perfect-L1-L1-im0e6-im1e3-all.txt"   # Input text file with 3 images per line
    ORIGINAL_PREFIX = "/gpy/data/vision.middlebury.edu/stereo/data/scenes2014"   # Original base path to replace
    NEW_PREFIX = "/workspace/data/scenes2014"        # New base path for copied files
    OUTPUT_TXT = "test_pair_list.txt"       # Output text file with new paths
    
    # Execute copy operation (set overwrite=True to replace existing files)
    copy_image_triples(
        input_txt=INPUT_TXT,
        original_prefix=ORIGINAL_PREFIX,
        new_prefix=NEW_PREFIX,
        output_txt=OUTPUT_TXT,
        overwrite=False
    )
    