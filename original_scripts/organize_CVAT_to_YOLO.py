'''
Converts an annotation dataset downloaded from CVAT (Ultralytics YOLO Detection 1.0)
into the format required to fine-tune YOLOv11 for a detection task.

The dataset is re-organized in place, i.e., in the same folder.
If a separate test dataset is split off, then it is placed in a new folder.

Folder structure for original (CVAT) dataset:
- ROOT FOLDER
-- images
--- image1.png
--- image2.png
--- etc...
-- test
-- CVAT_dataset
--- labels
---- train
----- image1.txt
----- image2.txt
----- etc...
--- data.yaml
--- train.txt

Folder structure of the resulting YOLO dataset (required for YOLO training):
- ROOT FOLDER
-- CVAT_dataset_now_in_YOLO
--- images
---- train
---- val
--- labels
---- train
---- val
--- data.yaml
-- test
--- images
---- val
--- labels
---- val
--- data.yaml

In the resulting dataset, the sub-folder within images should contain image files,
and the sub-folders within labels should contain .txt files.
'''

import os
import shutil
import random
from collections import defaultdict
import argparse
import yaml

def group_files_by_individual(files):
    '''Groups a list of files by individual names.

    Assumes that the individual name is indicated before the
    first underscore in the filename.'''

    files_by_individual = defaultdict(list)
    
    for file in files:
        # Extract individual name as part before first underscore.
        individual_name = file.split("_")[0]

        files_by_individual[individual_name].append(file)
    
    return files_by_individual

def split_test(all_files, data_folder, test_folder, test_size,
               group_individuals, seed):
    '''Splits off test set.'''

    random.seed(seed)
    
    os.makedirs(test_folder, exist_ok=True)
    os.makedirs(os.path.join(test_folder, 'labels', 'val'), exist_ok=True)
    
    # Group training files by individual.
    if group_individuals:
        files_by_individual = group_files_by_individual(all_files)

    else:
        files_by_individual = {"all-samples" : all_files}

    # Initialize training and testing file lists.
    train_files = []
    test_files = []

    print("\nSPLITTING TEST SET...")
    print("Number of total files:", len(all_files))
    print()
    
    for individual, files in files_by_individual.items():
        # Determine number of test files to split off for the individual (at least 1).
        num_files_to_split = max(1, int(len(files) * test_size))
        
        files_to_split = random.sample(files, num_files_to_split)

        print("Splitting off", len(files_to_split), "for", individual, "...")
        
        for file in files:
            if file in files_to_split:
                test_files.append(file)

                # Check if label file exists (only if there is detection in the given image).
                label_filename = file.replace('.png', '.txt')
                label_src_path = os.path.join(data_folder, 'labels', 'train', label_filename)
                
                if os.path.exists(label_src_path):
                    dest_path = os.path.join(test_folder, 'labels', 'val', label_filename)
                    print("Moving", label_src_path, "to", dest_path, "...")     
                    shutil.move(label_src_path, dest_path)   

            else:
                train_files.append(file)

        print()

    print(f"\nTotal number of test files:", len(test_files))
    print()

    return train_files, test_files

def split_val(all_files, data_folder, val_size, group_individuals, seed):
    '''Splits off validation set.'''

    random.seed(seed)

    # Create folder for validation data.
    val_folder = os.path.join(data_folder, 'labels', 'val')
    os.makedirs(val_folder, exist_ok=True)

    # Group training files by individual.
    if group_individuals:
        files_by_individual = group_files_by_individual(all_files)

    else:
        files_by_individual = {"all-samples" : all_files}

    # Initialize training and testing file lists.
    train_files = []
    val_files = []

    for individual, files in files_by_individual.items():
        # Determine number of validation files to split off for the individual (at least 1).
        num_files_to_split = max(1, int(len(files) * val_size))
        
        files_to_split = random.sample(files, num_files_to_split)

        print("\nSPLITTING VALIDATION SET...")
        print("Number of total files:", len(files))
        print("Number of test files:", len(files_to_split))
        print()
        
        for file in files:
            if file in files_to_split:
                val_files.append(file)

                # Copy test file to test directory.
                src_path = os.path.join(data_folder, 'labels', 'train', file.replace(".png", ".txt"))

                # Check if label file exists (only if there is detection in the given image).
                if os.path.exists(src_path):
                    dest_path = os.path.join(val_folder, file.replace(".png", ".txt"))
                    shutil.move(src_path, dest_path)

                    print(src_path, 'moved to', dest_path)

                else:
                    print(f'Warning, label does not exist for {file}')           

            else:
                train_files.append(file)

    print()
    return train_files, val_files

def update_data_yaml(old_yaml, new_yaml, data_folder):
    '''Updates the data.yaml file for the YOLO annotations.'''
    
    # Load the old YAML file
    with open(old_yaml, 'r') as file:
        data = yaml.safe_load(file)
    
    # Extract class names from the old YAML file.
    names = data.get('names', {})
    
    # Create the new YAML structure
    new_data = {
        'names': names,
        'path': os.path.abspath(data_folder),
        'train': os.path.join('images', 'train'),
        'val': os.path.join('images', 'val')
    }
    
    # Save the new YAML file
    with open(new_yaml, 'w') as file:
        yaml.dump(new_data, file, default_flow_style=False)

def main(args):
    data_folder = args.data_location

    # Extract dataset name from the data folder path.
    dataset_name = os.path.basename(os.path.normpath(data_folder))

    # Define test folder location.
    test_folder = os.path.join(args.test_location, dataset_name)
    
    images_folder = args.images_location

    # Read all file names in the dataset into a list
    with open(os.path.join(data_folder, 'train.txt'), "r") as file:
        files = [
            os.path.basename(line.strip()).replace('.png', '.txt')
            for line in file
        ]

    # Full size of the original dataset.
    full_sample_size = len(files)
    
    # Split off test set.
    if args.split_test:
        train_files, test_files = split_test(files, data_folder, test_folder, args.test_size,
                                             args.group_individuals, args.seed)

    else:
        # If no test set is split off, save the whole sample as the training set.
        train_files = files
        test_files = []

    # Split off validation set from (remaining) training set.
    if args.split_val:
        train_sample_size = len(train_files)
        
        # Adjust validation size if test set has been split off.
        val_size = full_sample_size * args.val_size / train_sample_size
        
        train_files, val_files = split_val(train_files, data_folder, val_size,
                                           args.group_individuals, args.seed)

    else:
        val_files = []

    # Remove the train.txt file generated by CVAT.
    if args.remove_traintxt:
        train_txt_path = os.path.join(data_folder, 'train.txt')

        if os.path.exists(train_txt_path):
            os.remove(train_txt_path)

    # Copy images to correct directories.
    splits = {'train' : train_files, 'val' : val_files, 'test' : test_files}

    for split, files in splits.items():
        if split != 'test':
            if len(files) > 0:
                os.makedirs(os.path.join(data_folder, 'images', split), exist_ok=True)
                        
            for file in files:
                image_file = file.replace('.txt', '.png')

                shutil.copy(
                    os.path.join(images_folder, image_file),
                    os.path.join(data_folder, 'images', split, image_file)
                )
                
        else:
            if len(files) > 0:
                os.makedirs(os.path.join(test_folder, 'images', 'val'), exist_ok=True)

            for file in files:
                image_file = file.replace('.txt', '.png')

                shutil.copy(
                    os.path.join(images_folder, image_file),
                    os.path.join(test_folder, 'images', 'val', image_file)
                )

    # Update data.yaml file
    update_data_yaml(
        os.path.join(data_folder, 'data.yaml'),
        os.path.join(data_folder, 'data.yaml'),
        data_folder
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--data_location", type=str, help="Location of the original dataset.")
    parser.add_argument("--test_location", type=str, default="test_sets", help="Location to save test set.")
    parser.add_argument("--images_location", type=str, help="Location of the images in the dataset.")
    parser.add_argument("--split_test", type=bool, default=True, help="Split off test set.")
    parser.add_argument("--remove_traintxt", type=bool, default=True, help="Remove the train.txt file generated by CVAT.")
    parser.add_argument("--split_val", type=bool, default=True, help="Split off validation set.")
    parser.add_argument("--test_size", type=float, default=0.2, help="Ratio of the test set (0 to 1).")
    parser.add_argument("--val_size", type=float, default=0.1, help="Ratio of the validation set (0 to 1).")
    parser.add_argument("--group_individuals", type=bool, default=False, help="Groups samples by individuals to preserve class balances. Default: False.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")

    args = parser.parse_args()
    
    main(args)
