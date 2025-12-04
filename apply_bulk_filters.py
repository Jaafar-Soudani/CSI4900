import argparse
import subprocess
import random
import os
from termcolor import colored
import threading
import sys

iou_mutex = threading.Lock()

GLOBAL_IOU_GAIN = -2

def run_compute_from_cmd(do_nothing_threshold, max_iterations, number_of_samples_per_iteration, min_iou_gain):
    cmd = [
        "python", "apply_filters.py", "compute",
        "--do-nothing", str(do_nothing_threshold),
        "--max-iter", str(max_iterations),
        "--num-per-iter", str(number_of_samples_per_iteration),
        "--min-iou", str(min_iou_gain)
    ]
    subprocess.run(cmd)
    # process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    # for line in process.stdout:
    #     print(f"    {line}", end="")  
    # for line in process.stderr:
    #     print(f"    {line}", end="", file=sys.stderr)  

    # process.wait()

def run_test_from_cmd(do_nothing_threshold, max_iterations, number_of_samples_per_iteration, min_iou_gain):
    json_file_path = f"transformations/transformations_{do_nothing_threshold}_{max_iterations}_{number_of_samples_per_iteration}_{min_iou_gain}.json"
    json_best_path = f"transformations/best_transformation.json"

    cmd = [
        "python", "apply_filters.py", "exec", json_file_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    stdout = result.stdout

    iou_gain = float(stdout.strip())
    global GLOBAL_IOU_GAIN
    with iou_mutex:
        if iou_gain > GLOBAL_IOU_GAIN: 
            GLOBAL_IOU_GAIN = iou_gain
            data = None
            with open(json_file_path, 'rb') as source_file:
                data = source_file.read()
            with open(json_best_path, 'wb') as dest_file:
                dest_file.write(data)
            return True
        return False


def run_test_on_all_existing_transformations():
    json_file_path = f"transformations/"
    json_best_path = f"results/best_transformation.json"
    meta_best_path = f"results/meta.txt"
    global GLOBAL_IOU_GAIN
    for transformation_file in os.listdir(json_file_path):
        transformation_full_file_path = f"{json_file_path}{transformation_file}"
        print(
                colored(
                    f"Testing: {transformation_full_file_path}",
                    "yellow")
            )
        cmd = [
            "python", "apply_filters.py", "exec", f"{transformation_full_file_path}"
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        stdout = result.stdout
        
        iou_gain = float(stdout.strip())
        if iou_gain > GLOBAL_IOU_GAIN and iou_gain > 0: 
            GLOBAL_IOU_GAIN = iou_gain
            data = None
            with open(transformation_full_file_path, 'rb') as source_file:
                data = source_file.read()
            with open(json_best_path, 'wb') as dest_file:
                dest_file.write(data)
            with open(meta_best_path, 'w') as dest_meta: 
                dest_meta.writelines(f"Best iou improvement: {iou_gain}")
            print(colored(f"This is better {iou_gain:.4f}", "green"))
        else:
            print(colored(f"Existing is better {iou_gain:.4f}", "red"))
           
def run_save_vid_on_all_existing_transformations():
    json_file_path = f"transformations/"
    for filename in os.listdir(json_file_path):
        json_fullname = f"{json_file_path}{filename}"
        cmd = [
            "python", "apply_filters.py", "save_vid", f"{json_fullname}"
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        stdout = result.stdout
        values = stdout.split()
        print(f"{json_fullname} results in an iou increase of {values[0]} and confidence increase of {values[1]}")

DO_NOTHING_RANGE = (2, 2)
MAX_ITER_RANGE = (3, 7)
NUM_PER_ITER_RANGE = (3, 7)
MIN_IOU_GAIN_RANGE = (0.5, 0.8)


def run_compute_and_test():
    do_nothing_threshold =  random.randint(DO_NOTHING_RANGE[0], DO_NOTHING_RANGE[1])
    max_iterations = random.randint(MAX_ITER_RANGE[0], MAX_ITER_RANGE[1])
    number_of_samples = random.randint(NUM_PER_ITER_RANGE[0], NUM_PER_ITER_RANGE[1])
    min_iou_gain = random.uniform(*MIN_IOU_GAIN_RANGE)
    
    
    print(
        colored(
            f"Generating: transformations/transformations_{do_nothing_threshold}_{max_iterations}_{number_of_samples}_{min_iou_gain}.json", 
            "yellow")
    )
    run_compute_from_cmd(do_nothing_threshold, max_iterations, number_of_samples, min_iou_gain)
    print(
        colored(
            f"Testing: transformations/transformations_{do_nothing_threshold}_{max_iterations}_{number_of_samples}_{min_iou_gain}.json",
            "yellow")
    )

    if(run_test_from_cmd(do_nothing_threshold, max_iterations, number_of_samples, min_iou_gain)):
        print(
            colored(
                f"transformations/transformations_{do_nothing_threshold}_{max_iterations}_{number_of_samples}_{min_iou_gain}.json is better",
                "green")
        )
    else:
        print(
            colored(
                f"transformations/transformations_{do_nothing_threshold}_{max_iterations}_{number_of_samples}_{min_iou_gain}.json is worse",
                "red")
        )



if __name__ == "__main__2":
    run_test_on_all_existing_transformations()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("inputs", nargs="*")

    parser.add_argument("--num-threads", type=int, default=20)
    args = parser.parse_args()
    inputs = args.inputs

    if len(inputs) > 0 and inputs[0].lower() == "test":
        run_test_on_all_existing_transformations()
    elif len(inputs) > 0 and inputs[0].lower() == "save":
        run_save_vid_on_all_existing_transformations()
    else:

        number_of_threads = args.num_threads
        max_parallel_threads = 7

        threads = []
        while number_of_threads > 0: 

            for i in range(min(number_of_threads, max_parallel_threads)):
                thread = threading.Thread(target=run_compute_and_test, name=f"Thread-{i+1}")
                threads.append(thread)
                thread.start()
            number_of_threads -= max_parallel_threads
            for thread in threads:
                thread.join()