This repo needs some manual steps to set up properly for running the algorithm

Sample script for settuing up all components (some commands are only placeholders and indicate manual steps) 
## 
```bash
mkdir images
mkdir images/inputs ## populate inputs with "clean" images
## setup for generating blender images
mkdir images/inputs/temp_blender # will contain generated textures for blender 
mkdir images/inputs/temp_blender/output # Will be populated by the "dirtified" images from blender
## example setup for test video "vid1" 
mkdir images/test 
mkdir images/test/vid1
cd images/test/vid
touch vid1.mp4 # populate vid1 folder with vid1.mp3
mkdir out 
ffmpeg -ss 0 -to 60 -i vid1.mp4 -vf "fps=0.5" out/output_%03d.png ## ffmpeg to generate images in out vid1/out
mkdir VoTT 
#> populate VoTT with annotations
cd ../../..
## output folder to save videos to
mkdir images/video_out


mkdir yolo
cd yolo 
touch yolo11n-seg.pt #download weights for segmentation model
touch yolo11n.pt  #download weights for detection model

```

All paths are modifiable constant values in  ``apply_filters.py``
``apply_filters_bulk.py`` is a utility to manage multiple runs of ``apply_filters.py``
constants in ``apply_filters_bulk.py`` contain the ranges for the random values used

For running on non-cuda GPUs: change the ``init()`` function in ``apply_filters.py``
Sample execution: 
```bash
python apply_filters.py generate # generate a number of dirty images using fog.blend
python apply_bulk_filters.py --num-threads 100 # run 100 run throughs of apply_filters compute with random arguments
python apply_bulk_filters.py test # will test all generated transformations, save result in results/best_transformation.json and iou in results/meta.txt
python apply_builk_filters.py save # saves a video for each transformation from transformations/s inputs/video_out/

