import json
import cv2 
from ultralytics import YOLO
import numpy as np
import torch
import os
import random
import subprocess
import time
import functools
import inspect
from termcolor import colored
from enum import Enum, auto
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import argparse
from glob import glob
from enum import Enum, auto

def timeit(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        # Get argument names and their values
        bound_args = inspect.signature(func).bind(*args, **kwargs)
        bound_args.apply_defaults()
        args_str = ", ".join(f"{name}={value!r}" for name, value in bound_args.arguments.items()).replace('\n', ' ')
        print_args_str = f"{args_str[:100]}..." if len(args_str) > 100 else args_str
        start_msg = colored(f"{func.__name__} start with {print_args_str}", "yellow")
        print(start_msg)

        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        end_time = time.perf_counter()

        duration = (end_time - start_time) 

        finish_msg = colored(f"{func.__name__} finish. Execution took {duration:.2f}s.", "green")
        print(finish_msg)

        return result
    return wrapper


YOLO_SEG_PATH = "yolo/yolo11n-seg.pt"
YOLO_BBOX_PATH = "yolo/yolo11n.pt"


BLENDER_TEXTURE_FILE_PATH = "images/temp_blender/"
BLENDER_MASKED_IMG_NAME = "seg_mask.png"
BLENDER_RAW_IMG_NAME = "raw_img.png"

BLENDER_RENDER_PATH = "images/temp_blender/output/"
BLENDER_FILE_FULL_PATH = "fog.blend"

INPUTS_FILE_PATH = "images/inputs/"
OUTPUT_TRANSFORMATIONS_FILEPATH = "transformations/"
OUTPUT_TRANSFORMATIONS_NAME = "transformations"


INPUT_TEST_CHOSEN = "vid3"
INPUT_TEST_PATH = f"images/test/{INPUT_TEST_CHOSEN}/out/"
INPUT_TEST_VOTTPATH = f"images/test/{INPUT_TEST_CHOSEN}/VoTT/"

OUTPUT_VIDEO_PATH = "images/video_out/"

DISPLAY_TEST = True


# frames per second
RUN_EXEC_FRAMERATE = 1000
OUTPUT_VIDEO_FPS = 2
# Number of files to be genearted from blender
NUMBER_OF_SAMPLED_FILES = 100

DO_NOTHING_THRESHOLD = 5
MAX_ITERATIONS = 100
NUMBER_OF_SAMPLES_PER_ITERATION = 20
MINIMUM_IOU_GAIN = 0.5


MINIMUM_ACCEPTABLE_IOU = 0.5

IMG_TRANS_PARAM_CONTRAST = 1.2
IMG_TRANS_PARAM_BRIGHTNESS = 1.2
IMG_TRANS_PARAM_COLOR = 1.1
IMG_TRANS_PARAM_GAMMA = 0.7
IMG_TRANS_PARAM_UNSHARP_RAD = 2
IMG_TRANS_PARAM_UNSHARP_PERC = 150
IMG_TRANS_PARAM_UNSHARP_THRES = 3
IMG_TRANS_PARAM_KERNEL_LEN = 7

yolo_seg = None
yolo_bbox = None
font = cv2.FONT_HERSHEY_SIMPLEX

def init():
    device = torch.device("cuda")

    torch.set_printoptions(precision=10)
    global yolo_bbox
    global yolo_seg
    yolo_seg = YOLO(YOLO_SEG_PATH).to(device)
    yolo_bbox = YOLO(YOLO_BBOX_PATH).to(device)



@timeit
def generate_blender_textures(input_img):
    img = cv2.imread(input_img)
    img_bgra = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    ## save the raw img
    cv2.imwrite(f"{BLENDER_TEXTURE_FILE_PATH}{BLENDER_RAW_IMG_NAME}", img_bgra)
    results = yolo_seg.predict(
        source=img.copy(), 
        save=False, 
        save_txt=False, 
        stream=True, 
        retina_masks=True, 
        verbose=False
    )
    for result in results:
        masks = result.masks.data

        mask_np = masks.cpu().numpy()

        merged_mask = np.max(mask_np, axis=0).astype(np.uint8)

        kernel = np.ones((5, 5), np.uint8)
        merged_mask = cv2.erode(merged_mask, kernel, iterations=1)

        img_bgra = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        alpha_channel = (merged_mask * 255).astype(np.uint8)
        img_bgra[:, :, 3] = alpha_channel

    #save the masked img
    cv2.imwrite(f"{BLENDER_TEXTURE_FILE_PATH}{BLENDER_MASKED_IMG_NAME}", img_bgra)

@timeit
def run_blender_generation(output_file_path):
    command = [
        "blender",
        "-b", BLENDER_FILE_FULL_PATH,
        "-o", f"//{output_file_path}",
        "-F", "PNG",
        "-f", "1"
    ]

    subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

@timeit
def resize_blender_output(input_path, output_path):
    with Image.open(input_path) as ref, Image.open(output_path) as img:
        resized = img.resize(ref.size, Image.LANCZOS)
        resized.save(output_path)

@timeit
def get_n_random_input_imgs(N):
    all_files = [
            os.path.join(INPUTS_FILE_PATH, f)
            for f in os.listdir(INPUTS_FILE_PATH)
            if os.path.isfile(os.path.join(INPUTS_FILE_PATH, f))
        ]
    return random.sample(all_files, N)

def get_bboxes(bbox_img):
    frame = bbox_img
    
    results = yolo_bbox.track(frame, stream=True, verbose=False)

    result_boxes = []
    for result in results:
        for box in result.boxes:
            if box.conf[0] > 0.5:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                result_boxes.append([x1, y1, x2, y2])
    return result_boxes

def get_bboxes_and_conf(bbox_img):
    frame = bbox_img
    
    results = yolo_bbox.track(frame, stream=True, verbose=False)

    result_boxes = []
    result_conf = []
    for result in results:
        for box in result.boxes:
            if box.conf[0]  > 0.5:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                result_boxes.append([x1, y1, x2, y2])
                result_conf.append(float(box.conf[0]))
    return result_boxes, result_conf



class TransformationType(Enum):
    ENHANCE_CONTRAST = auto()
    ENHANCE_BRIGHTNESS = auto()
    DECREASE_CONTRAST = auto()
    DECREASE_BRIGHTNESS = auto()
    DO_NOTHING = auto()
    HISTOGRAM_EQUALIZE = auto()
    SHARPENING = auto()
    AUTOCONTRAST = auto()
    COLOR_ENHANCE = auto()
    UNSHARP_MASK = auto()
    EDGE_ENHANCE = auto()
    DETAIL_ENHANCE = auto()
    GAMMA_CORRECTION = auto()
    MEDIAN_FREQUENCY = auto()
    LOW_PASS = auto()
    HIGH_PASS = auto()
    CLAHE = auto()
    BILATERAL_FILTERING = auto()
    CONTRAST_STRETCHING = auto()

ALL_TRANSFORM_TYPES = list(TransformationType)

def transform_image(image, transform_type):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)

    match transform_type:
        case TransformationType.ENHANCE_CONTRAST:
            pil = ImageEnhance.Contrast(pil).enhance(IMG_TRANS_PARAM_CONTRAST)
        case TransformationType.DECREASE_CONTRAST:
            pil = ImageEnhance.Contrast(pil).enhance(IMG_TRANS_PARAM_CONTRAST)
        case TransformationType.ENHANCE_BRIGHTNESS:
            pil = ImageEnhance.Brightness(pil).enhance(IMG_TRANS_PARAM_BRIGHTNESS)
        case TransformationType.DECREASE_BRIGHTNESS: 
            pil = ImageEnhance.Brightness(pil).enhance(-IMG_TRANS_PARAM_BRIGHTNESS)
        case TransformationType.DO_NOTHING:
            pass
        case TransformationType.HISTOGRAM_EQUALIZE:
            pil = ImageOps.equalize(pil)
        case TransformationType.SHARPENING:
            pil = pil.filter(ImageFilter.SHARPEN)
        case TransformationType.AUTOCONTRAST:
            pil = ImageOps.autocontrast(pil)
        case TransformationType.COLOR_ENHANCE:
            pil = ImageEnhance.Color(pil).enhance(IMG_TRANS_PARAM_COLOR)
        case TransformationType.UNSHARP_MASK:
            pil = pil.filter(ImageFilter.UnsharpMask(radius=IMG_TRANS_PARAM_UNSHARP_RAD, percent=IMG_TRANS_PARAM_UNSHARP_PERC, threshold=IMG_TRANS_PARAM_UNSHARP_THRES))
        case TransformationType.EDGE_ENHANCE:
            pil = pil.filter(ImageFilter.EDGE_ENHANCE)
        case TransformationType.DETAIL_ENHANCE:
            pil = pil.filter(ImageFilter.DETAIL)
        case TransformationType.GAMMA_CORRECTION:
            gamma = IMG_TRANS_PARAM_GAMMA
            lut = [int((i / 255) ** gamma * 255) for i in range(256)]
            pil = pil.point(lut * len(pil.getbands()))
        case TransformationType.MEDIAN_FREQUENCY:
            arr = np.array(pil)
            arr = cv2.medianBlur(arr, IMG_TRANS_PARAM_KERNEL_LEN)
            pil = Image.fromarray(arr)

        case TransformationType.LOW_PASS:
            arr = np.array(pil)
            arr = cv2.GaussianBlur(arr, (IMG_TRANS_PARAM_KERNEL_LEN, IMG_TRANS_PARAM_KERNEL_LEN), 0)
            pil = Image.fromarray(arr)

        case TransformationType.HIGH_PASS:
            arr = np.array(pil)
            low = cv2.GaussianBlur(arr, (9, 9), 0)
            high = cv2.subtract(low, arr) 
            high = cv2.GaussianBlur(high, (3, 3), 0)
            rr = 0.4
            arr = cv2.add(cv2.multiply(low, rr), cv2.multiply(high, 1- rr))
            pil = Image.fromarray(arr)
        case TransformationType.CLAHE:
            open_cv_image = np.array(pil)
            open_cv_image = cv2.cvtColor(open_cv_image, cv2.COLOR_RGB2BGR)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            lab = cv2.cvtColor(open_cv_image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            l = clahe.apply(l)
            lab = cv2.merge((l, a, b))
            open_cv_image = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            pil = Image.fromarray(cv2.cvtColor(open_cv_image, cv2.COLOR_BGR2RGB))
        
        case TransformationType.BILATERAL_FILTERING:
            open_cv_image = np.array(pil)
            open_cv_image = cv2.cvtColor(open_cv_image, cv2.COLOR_RGB2BGR)
            open_cv_image = cv2.bilateralFilter(open_cv_image, d=9, sigmaColor=75, sigmaSpace=75)
            pil = Image.fromarray(cv2.cvtColor(open_cv_image, cv2.COLOR_BGR2RGB))
        
        case TransformationType.CONTRAST_STRETCHING:
            np_image = np.array(pil)
            p2, p98 = np.percentile(np_image, (2, 98))
            np_image = np.clip(np_image, p2, p98)
            np_image = (np_image - np.min(np_image)) * (255.0 / np.max(np_image))
            pil = Image.fromarray(np.uint8(np_image))
    out_rgb = np.array(pil)
    return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

def intersection_over_union(boxA, boxB):
    # determine the (x, y)-coordinates of the intersection rectangle
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    # compute the area of intersection rectangle
    interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)

    # compute the area of both the prediction and ground-truth
    # rectangles
    boxAArea = (boxA[2] - boxA[0] + 1) * (boxA[3] - boxA[1] + 1)
    boxBArea = (boxB[2] - boxB[0] + 1) * (boxB[3] - boxB[1] + 1)

    # compute the intersection over union by taking the intersection
    # area and dividing it by the sum of prediction + ground-truth
    # areas - the interesection area
    iou = interArea / float(boxAArea + boxBArea - interArea)

    # return the intersection over union value
    return iou

def iou_bulk(bboxes_a, bboxes_b):
    a = list(bboxes_a)
    b = list(bboxes_b)
    if not a or not b:
        return 0.0

    total = 0.0
    for aa in a:
        best_iou = 0.0
        best_idx = -1
        for i, bb in enumerate(b):
            iou = intersection_over_union(aa, bb)
            if MINIMUM_ACCEPTABLE_IOU > iou:
                continue
            if iou > best_iou:
                best_iou = iou
                best_idx = i
        if best_idx >= 0:
            total += best_iou
            b.pop(best_idx)

    # total += 0.0 * len(a)  
    #return total / max(len(bboxes_a), len(bboxes_b))
    return total / max(len(bboxes_b), 1)




@timeit
def test_transformations(clean_img, dirty_img, previous_iou=0):
    best_iou = previous_iou
    best_transformation = TransformationType.DO_NOTHING
    for transformation in ALL_TRANSFORM_TYPES: 
        transformed_img = transform_image(dirty_img, transformation)
        # cv2.imshow("test", transformed_img)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()
        bboxes_clean = get_bboxes(clean_img)
        bboxes_transformed = get_bboxes(transformed_img)
        current_iou = iou_bulk(bboxes_transformed, bboxes_clean)

        if current_iou > best_iou: 
            best_iou = current_iou
            best_transformation = transformation
    return {"transformation": best_transformation , "iou": best_iou}
    
#@timeit
def test_transformations_arr(clean_img_arr, dirty_img_arr, previous_iou=0):
    best_iou = previous_iou
    best_transformation = TransformationType.DO_NOTHING
    clean_img_bboxes_collection = []
    for idx in range(len(clean_img_arr)):
        clean_img_bboxes_collection.append(get_bboxes(clean_img_arr[idx]))
    for transformation in ALL_TRANSFORM_TYPES: 
        iou_avg = 0
        for idx in range(len(clean_img_arr)):
            transformed_img = transform_image(dirty_img_arr[idx], transformation)
            bboxes_clean = clean_img_bboxes_collection[idx]
            bboxes_transformed = get_bboxes(transformed_img)
            iou_avg += iou_bulk(bboxes_clean, bboxes_transformed)
        iou_avg = iou_avg / len(clean_img_arr)
        #print(f"{transformation} has average IoU {iou_avg}")
        if iou_avg > best_iou:
            best_iou = iou_avg
            best_transformation = transformation
    return {"transformation": best_transformation , "iou": best_iou}

def apply_transformations(blender_img, transformations_arr):
    toRetImg = blender_img
    for transformation in transformations_arr:
        toRetImg = transform_image(toRetImg, transformation)
    return toRetImg

def get_generated_images():
    source_files = []
    for generated_img in os.listdir(BLENDER_RENDER_PATH):
        source_name = generated_img.replace("0001.png", "")
        source_img = f"{INPUTS_FILE_PATH}{source_name}"
        source_files.append(source_img)
    return source_files

def generate_blender_images():
    init()

    input_imgs = get_n_random_input_imgs(NUMBER_OF_SAMPLED_FILES)
    for input_img in input_imgs:
        try:
            blender_file_path = f"{BLENDER_RENDER_PATH}{input_img.split('/')[-1]}"
            generate_blender_textures(input_img)
            run_blender_generation(blender_file_path)
            blender_file_path = f"{blender_file_path}0001.png"
            resize_blender_output(input_img, blender_file_path)
        except:
            pass

def display_random_image(input_img_data_arr, transformed_image_arr):
    idx = random.randint(0, len(input_img_data_arr) - 1)
    
    bbox_array_1 = get_bboxes(input_img_data_arr[idx])
    bbox_array_2 = get_bboxes(transformed_image_arr[idx])
     
    original_image = input_img_data_arr[idx].copy()  
    for bbox in bbox_array_1:
        x, y, x2, y2 = bbox
        cv2.rectangle(original_image, (x, y), (x2, y2), (0, 0, 255), 2)  
        cv2.putText(original_image, "original", (x, y - 10), font, 0.5, (0, 0, 255), 2, cv2.LINE_AA)  
    
    for bbox in bbox_array_2:
        x, y, x2, y2 = bbox
        cv2.rectangle(original_image, (x, y), (x2, y2), (255, 0, 0), 2)  
        cv2.putText(original_image, "transformed", (x, y2 + 10), font, 0.5, (255, 0, 0), 2, cv2.LINE_AA)  

    
    transformed_image = transformed_image_arr[idx].copy()  
    
    for bbox in bbox_array_1:
        x, y, x2, y2 = bbox
        cv2.rectangle(transformed_image, (x, y), (x2, y2), (0, 0, 255), 2)  
        cv2.putText(transformed_image, "original", (x, y - 10), font, 0.5, (0, 0, 255), 2, cv2.LINE_AA) 
    for bbox in bbox_array_2:
        x, y, x2, y2 = bbox
        cv2.rectangle(transformed_image, (x, y), (x2, y2), (255, 0, 0), 2)  
        cv2.putText(transformed_image, "transformed", (x, y2 + 10), font, 0.5, (255, 0, 0), 2, cv2.LINE_AA)  

    combined_image = np.vstack((original_image, transformed_image))
    
    cv2.imwrite('output_image.jpg', combined_image)

def print_help(error_message):
    print(f"{error_message}\nUsage:\n -To generate dirty images:\t\tpython apply_filter.py generate\n -To run the transformations algorithm:\tpython apply_filters.py compute [--do-nothing <n>] [--max-iter <n>] [--num-per-iter <n>] [--min-iou <n>]\n -To test the algorithm:\t\tpython apply_filters.py exec <transformations_json_filepath>\n -To run and save a video:\t\tpython apply_filters.py save_vid <transformations_json_filepath>")

def save_transformations_arr(transformations):
    json_to_save = [t.name for t in transformations]
    with open(f"{OUTPUT_TRANSFORMATIONS_FILEPATH}{OUTPUT_TRANSFORMATIONS_NAME}.json", 'w') as file:
        json.dump(json_to_save, file)

    with open(f"{OUTPUT_TRANSFORMATIONS_FILEPATH}{OUTPUT_TRANSFORMATIONS_NAME}_{DO_NOTHING_THRESHOLD}_{MAX_ITERATIONS}_{NUMBER_OF_SAMPLES_PER_ITERATION}_{MINIMUM_IOU_GAIN}.json", 'w') as file:
        json.dump(json_to_save, file)

def run_image_trans_algo():
    init()

    input_imgs = get_generated_images()
    previous_iou = -1
    transformations = []
    ConsecutiveNones = 0   
    iterations = 0

    input_img_data_arr_raw = []
    blender_img_data_arr_raw = []
    for in_img_idx in range(len(input_imgs)):
        input_img = input_imgs[in_img_idx]
        input_img_data_arr_raw.append(cv2.imread(input_img))
        blender_file_path = f"{BLENDER_RENDER_PATH}{input_img.split('/')[-1]}0001.png"
        blender_img_Data = cv2.imread(blender_file_path)
        blender_img_data_arr_raw.append(blender_img_Data)
    while  ConsecutiveNones < DO_NOTHING_THRESHOLD and iterations < MAX_ITERATIONS:  
        transformed_image_arr = []

        iterations += 1

        indices = random.sample(range(len(input_img_data_arr_raw)-1), NUMBER_OF_SAMPLES_PER_ITERATION)

        input_img_data_arr = [input_img_data_arr_raw[i] for i in indices]
        blender_img_data_arr = [blender_img_data_arr_raw[i] for i in indices]


        for in_img_idx, _ in enumerate(blender_img_data_arr):
            transformed_image = apply_transformations(blender_img_data_arr[in_img_idx], transformations)
            transformed_image_arr.append(transformed_image)

        transformation_dict = test_transformations_arr(input_img_data_arr, transformed_image_arr, MINIMUM_IOU_GAIN)
        transformation = transformation_dict["transformation"]
        previous_iou = transformation_dict["iou"]

        transformations.append(transformation)
        print(f" >Best transformation is {transformation} with iou {previous_iou:.4f}")

        if(transformation == TransformationType.DO_NOTHING):
            ConsecutiveNones += 1
        else: 
            ConsecutiveNones = 0

        display_random_image(input_img_data_arr, transformed_image_arr) 

    print(f"Finished execution.\nBest iou of {previous_iou} was achieved by applying: \n\t{transformations}")
    save_transformations_arr(transformations)

def load_ground_truth(vottPath):
    out = {}
    for p in glob(os.path.join(vottPath, "*.json")):
        with open(p) as fp:
            data = json.load(fp)

        name = data["asset"]["name"]
        boxes = []
        for r in data["regions"]:
            b = r["boundingBox"]
            x1 = b["left"]
            y1 = b["top"]
            x2 = x1 + b["width"]
            y2 = y1 + b["height"]
            boxes.append([x1, y1, x2, y2])

        out[name] = boxes
    return out

def run_execute(file_to_use=None):
    init()

    transformations = []
    fname = f"{OUTPUT_TRANSFORMATIONS_FILEPATH}{OUTPUT_TRANSFORMATIONS_NAME}.json"
    if file_to_use: 
        fname = file_to_use
    with open(fname, "r") as file:
        loaded = json.load(file)
        transformations = [ TransformationType[L] for L in loaded]

    ground_truth_dict = load_ground_truth(INPUT_TEST_VOTTPATH)
    avg_iou_with_trans = 0.0
    avg_iou_with_no_trans = 0.0
    avg_counter = 0

    for img_path in os.listdir(INPUT_TEST_PATH):
        img = cv2.imread(f"{INPUT_TEST_PATH}{img_path}")
        transformed_image = apply_transformations(img, transformations)
        bbox_orig = get_bboxes(img)
        bbox_array = get_bboxes(transformed_image)

        bbox_ground_truth = ground_truth_dict[img_path] if img_path in ground_truth_dict else []


        iou_with_no_trans = iou_bulk(bbox_orig, bbox_ground_truth)
        iou_with_trans = iou_bulk(bbox_array, bbox_ground_truth)

        if len(bbox_ground_truth) > 0:
            avg_iou_with_trans += iou_with_trans
            avg_iou_with_no_trans += iou_with_no_trans
            avg_counter += 1

        

        if DISPLAY_TEST: 
            img = transformed_image

            for bbox in bbox_orig:
                 x, y, x2, y2 = bbox
                 cv2.rectangle(img, (x, y), (x2, y2), (0, 0, 255), 2)  
                 cv2.putText(img, "original", (x, y), font, 0.5, (0, 0, 255), 2, cv2.LINE_AA)  
            for bbox in bbox_ground_truth:
                x, y, x2, y2 = list(map(int, bbox))
                cv2.rectangle(img, (x, y), (x2, y2), (0, 255, 0), 2)  
                cv2.putText(img, "GT", (x, y), font, 0.5, (0, 255, 0), 2, cv2.LINE_AA)  

            for bbox in bbox_array:
                x, y, x2, y2 = bbox
                cv2.rectangle(img, (x, y), (x2, y2), (255, 0, 0), 2)  
                cv2.putText(img, "detected", (x2, y), font, 0.5, (255, 0, 0), 2, cv2.LINE_AA)  
                        
            avg_iou_gain = (avg_iou_with_trans - avg_iou_with_no_trans)/max(avg_counter, 1)
            cv2.rectangle(img, (0, 0), (300, 130), (100, 100, 100), -1)
            cv2.putText(img, f"No transformations IOU: {iou_with_no_trans:.4f}", (0, 40),font, 0.5,(255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(img, f"W/ transformations IOU: {iou_with_trans:.4f}", (0, 80),font, 0.5,(255, 255, 255), 1, cv2.LINE_AA)
            avg_iou_gain_color = (0, 0, 255) if avg_iou_gain < 0 else (0, 255, 0)
            cv2.putText(img, f"Average difference IOU: {avg_iou_gain:.4f}", (0, 120),font, 0.5,avg_iou_gain_color, 1, cv2.LINE_AA)
            
            cv2.imshow("Image", img)
            if RUN_EXEC_FRAMERATE != 0:
                cv2.waitKey(int(1000/RUN_EXEC_FRAMERATE))
    avg_iou_gain = (avg_iou_with_trans - avg_iou_with_no_trans)/avg_counter
    print(avg_iou_gain)
    if avg_iou_gain <= 0: 
        os.remove(fname)
    return avg_iou_gain


def run_and_save_vid(file_to_use=None):
    init()

    transformations = []
    fname = f"{OUTPUT_TRANSFORMATIONS_FILEPATH}{OUTPUT_TRANSFORMATIONS_NAME}.json"
    if file_to_use: 
        fname = file_to_use
    

    output_video_name = file_to_use.split("/")[-1].split("\\")[-1].replace("json", "mp4")
    output_video_fullpath= f"{OUTPUT_VIDEO_PATH}{output_video_name}"
    with open(fname, "r") as file:
        loaded = json.load(file)
        transformations = [ TransformationType[L] for L in loaded]

    frame_data_img = cv2.imread(os.path.join(INPUT_TEST_PATH, os.listdir(INPUT_TEST_PATH)[0]))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    frame_width = int(frame_data_img.shape[1])
    frame_height = int(frame_data_img.shape[0]) * 2
    out = cv2.VideoWriter(output_video_fullpath, fourcc, OUTPUT_VIDEO_FPS, (frame_width, frame_height))

    ground_truth_dict = load_ground_truth(INPUT_TEST_VOTTPATH)
    avg_iou_with_trans = 0.0
    avg_iou_with_no_trans = 0.0
    avg_counter = 0
    avg_conf_gain = 0.0
    for img_path in os.listdir(INPUT_TEST_PATH):
        img = cv2.imread(f"{INPUT_TEST_PATH}{img_path}")
        transformed_image = apply_transformations(img, transformations)
        bbox_orig, orig_conf = get_bboxes_and_conf(img)
        bbox_array, trans_conf = get_bboxes_and_conf(transformed_image)

        bbox_ground_truth = ground_truth_dict[img_path] if img_path in ground_truth_dict else []


        iou_with_no_trans = iou_bulk(bbox_orig, bbox_ground_truth)
        iou_with_trans = iou_bulk(bbox_array, bbox_ground_truth)

        if len(bbox_ground_truth) > 0:
            avg_iou_with_trans += iou_with_trans
            avg_iou_with_no_trans += iou_with_no_trans
            avg_counter += 1

        

        for bbox in bbox_ground_truth:
            x, y, x2, y2 = list(map(int, bbox))
            cv2.rectangle(img, (x, y), (x2, y2), (0, 255, 0), 2)  
            cv2.putText(img, "GT", (x, y), font, 0.5, (0, 255, 0), 2, cv2.LINE_AA)  
            
            cv2.rectangle(transformed_image, (x, y), (x2, y2), (0, 255, 0), 2)  
            cv2.putText(transformed_image, "GT", (x, y), font, 0.5, (0, 255, 0), 2, cv2.LINE_AA)  
        for bbox in bbox_orig:
                x, y, x2, y2 = bbox
                cv2.rectangle(img, (x, y), (x2, y2), (0, 0, 255), 2)  
                cv2.putText(img, "original", (x, y), font, 0.5, (0, 0, 255), 2, cv2.LINE_AA)  
        for bbox in bbox_array:
            x, y, x2, y2 = bbox
            cv2.rectangle(transformed_image, (x, y), (x2, y2), (255, 0, 0), 2)  
            cv2.putText(transformed_image, "detected", (x2, y), font, 0.5, (255, 0, 0), 2, cv2.LINE_AA)  
                    
        avg_iou_gain = (avg_iou_with_trans - avg_iou_with_no_trans)/max(avg_counter, 1)
        cv2.rectangle(img, (0, 0), (300, 130), (100, 100, 100), -1)
        cv2.putText(img, f"No transformations IOU: {iou_with_no_trans:.4f}", (0, 40),font, 0.5,(255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, f"W/ transformations IOU: {iou_with_trans:.4f}", (0, 80),font, 0.5,(255, 255, 255), 1, cv2.LINE_AA)
        avg_iou_gain_color = (0, 0, 255) if avg_iou_gain < 0 else (0, 255, 0)
        cv2.putText(img, f"Average difference IOU: {avg_iou_gain:.4f}", (0, 120),font, 0.5,avg_iou_gain_color, 1, cv2.LINE_AA)
        orig_conf_score = sum(orig_conf)/max(len(orig_conf), 1)
        trans_conf_score = sum(trans_conf)/max(len(trans_conf), 1)
        color = (0, 0, 255)
        if (trans_conf_score > orig_conf_score): 
            color = (0, 255, 0)
        cv2.rectangle(img, (0, 130), (400, 190), (230, 216, 173), -1)

        cv2.putText(img, f"No transformations avg confidence: {orig_conf_score:.4f}", (10, 150),font, 0.5,color, 1, cv2.LINE_AA)
        cv2.putText(img, f"W/ transformations avg confidence: {trans_conf_score:.4f}", (10, 180),font, 0.5,color, 1, cv2.LINE_AA)
        avg_conf_gain  += trans_conf_score - orig_conf_score
        
        out.write(np.vstack((img, transformed_image)))
    avg_iou_gain = (avg_iou_with_trans - avg_iou_with_no_trans)/avg_counter
    avg_conf_gain = avg_conf_gain / avg_counter
    out.release()
    print(avg_iou_gain)
    print(avg_conf_gain)


def main():
    global DO_NOTHING_THRESHOLD
    global MAX_ITERATIONS
    global NUMBER_OF_SAMPLES_PER_ITERATION
    global MINIMUM_IOU_GAIN

    inputs = []

    parser = argparse.ArgumentParser()

    parser.add_argument("inputs", nargs="*")

    parser.add_argument("--do-nothing", type=int, default=5)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--num-per-iter", type=int, default=20)
    parser.add_argument("--min-iou", type=float, default=0.5)

    args = parser.parse_args()

    inputs = args.inputs
    DO_NOTHING_THRESHOLD = args.do_nothing
    MAX_ITERATIONS = args.max_iter
    NUMBER_OF_SAMPLES_PER_ITERATION = args.num_per_iter
    MINIMUM_IOU_GAIN = args.min_iou

    if len(inputs) < 1:
        print_help("Missing argument")
        exit(1)

    if inputs[0].lower() == "generate":
        generate_blender_images()
        exit(0)
    
    if inputs[0].lower() == "compute":
        run_image_trans_algo()
        exit(0)

    if inputs[0].lower() == "exec":
        if len(inputs) < 2:
            run_execute()
        else: 
            run_execute(inputs[1])
        exit(0)
    if inputs[0].lower() == "save_vid":
        if len(inputs) < 2:
            run_and_save_vid()
        else: 
            run_and_save_vid(inputs[1])
        exit(0)

    print_help("Incorrect arguments supplied")
    exit(1)


if __name__== "__main__":
    main()
