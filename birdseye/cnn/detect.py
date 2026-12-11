"""Run the heatmap CNN over a flight and extract detections.

This is the pipeline of the published held-out detections, which were made by
birdseye_CNN_data/run_detector.py (LLM-written, sha256 ea2f4ea6...; it
reproduces results/17_holdout_pieranch/dets/val_014.txt). It is ported here on
the author's request and built from birdseye's own pieces:

- ``generator(224, 224, 3, use_heatmap=True)`` + the checkpoint's weights
  (same heatmaps as run_detector's rebuilt model, bit for bit);
- ``tile_inference.predict_frame_heatmap``: 224x224 tiles, overlap (30, 40);
- ``tile_inference.heatmap_detections``: blur, threshold, contours with area
  > 10, integer centroids, peak blurred confidence;
- ``geospatial.detector_bound``: centroids within 81.5 px of the edge dropped.

Per frame the stored image is remapped to the rectified frame first unless the
camera's images are already rectified (``cv2.initUndistortRectifyMap`` with
P = K, as v1 and run_detector). The detections are then in rectified pixels:
score them against ``flight.with_rectified_pixels()``.

Channel order: the models were trained on RGB tiles (``tile_loader`` decodes
PNGs with ``tf.io.decode_png``). v1 and run_detector fed ``cv2.imread``'s BGR
arrays to the model unchanged; ``bgr=True`` reproduces that.
"""

import cv2
import numpy as np

from birdseye.cnn.generator import generator
from birdseye.cnn.tile_inference import heatmap_detections, predict_frame_heatmap
from birdseye.evaluation.geospatial import detector_bound, in_quad
from birdseye.labels import Labels

TILE = (224, 224)


def load_heatmap_model(weights):
    """The heatmap generator with a checkpoint's weights."""
    model = generator(TILE[0], TILE[1], 3, use_heatmap=True)
    model.load_weights(str(weights))
    return model


def rectify_maps(camera):
    """``cv2.remap`` maps from the camera's distorted images to rectified ones
    with the same K."""
    return cv2.initUndistortRectifyMap(
        camera.K, camera.D, None, camera.K, (camera.width, camera.height), cv2.CV_32FC1
    )


def detect_image(image, model, thresh, quad, maps=None):
    """Detections in one image (H, W, 3 uint8, in the model's channel order).

    Returns integer centroids (N,2) inside ``quad`` and their confidences
    (N,), in contour order. ``maps`` (from ``rectify_maps``) remaps the image
    first.
    """
    if maps is not None:
        image = cv2.remap(image, maps[0], maps[1], interpolation=cv2.INTER_LINEAR)
    heatmap = predict_frame_heatmap(image, model, tile_size=TILE, verbose=0)
    centers, confidences, _ = heatmap_detections(heatmap, thresh)
    centers = np.array(centers, dtype=np.int64).reshape(-1, 2)
    confidences = np.array(confidences, dtype=np.float64)
    keep = in_quad(quad, centers, truncate=False)
    return centers[keep], confidences[keep]


def detect_flight(flight, camera, model, frames, thresh, buffer_px, bgr=False, progress=None):
    """Detections for ``frames`` of ``camera`` as ``Labels`` (value =
    confidence), frame by frame. Raises FileNotFoundError for a missing image.
    ``progress(n_done, n_total)`` is called after each frame if given."""
    cam = flight.cameras[camera]
    maps = None if cam.rectified else rectify_maps(cam)
    quad = detector_bound(cam.width, cam.height, buffer_px)
    paths = flight.frames[camera].image_path
    idx, images, xy, conf = [], [], [np.empty((0, 2), dtype=np.int64)], [np.empty(0)]
    for n, i in enumerate(frames, 1):
        image = cv2.imread(paths[i])
        if image is None:
            raise FileNotFoundError(paths[i])
        if not bgr:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        centers, confidences = detect_image(image, model, thresh, quad, maps)
        idx += [i] * len(centers)
        images += [paths[i]] * len(centers)
        xy.append(centers)
        conf.append(confidences)
        if progress is not None:
            progress(n, len(frames))
    return Labels(np.array(idx, dtype=np.int64), images, np.vstack(xy).astype(np.float64), np.concatenate(conf))
