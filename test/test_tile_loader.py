import numpy as np
import tensorflow as tf

from birdseye.cnn.generator import heatmap_head_deep
from birdseye.cnn.tile_loader import Augmentation, TileLoader

TILE = (224, 224)


def tile_and_label(value=128, marker=(40, 150)):
    """A uniform tile with one bright pixel, and a heatmap label with its peak
    at the same pixel (weight channel all ones)."""
    image = np.full((*TILE, 3), value, np.uint8)
    image[marker] = 255
    heat = np.zeros((*TILE, 1), np.float32)
    heat[marker] = 1.0
    return tf.constant(image), tf.constant(np.concatenate([heat, np.ones_like(heat)], axis=-1))


def augmented(loader, image, label, n, seed=0):
    """``n`` draws through ``Dataset.map``, i.e. under autograph as in training."""
    tf.random.set_seed(seed)
    ds = tf.data.Dataset.from_tensors((image, label)).repeat(n).map(loader.augment)
    return [(i.numpy(), lab.numpy()) for i, lab in ds]


def test_no_augmentation_is_the_identity():
    image, label = tile_and_label()
    loader = TileLoader(use_heatmaps=True, augmentation=Augmentation.none())
    for out, lab in augmented(loader, image, label, 5):
        assert np.array_equal(out, image.numpy()) and np.array_equal(lab, label.numpy())


def test_default_augmentation_keeps_the_intensity_range():
    """The old code cast [0, 1] floats with tf.cast and returned black tiles."""
    image, label = tile_and_label()
    loader = TileLoader(use_heatmaps=True)
    means = [out.mean() for out, _ in augmented(loader, image, label, 40)]
    assert min(means) > 40 and max(means) < 230
    assert any(abs(m - image.numpy().mean()) > 2 for m in means)  # something did change


def test_noise_has_the_requested_spread():
    image, label = tile_and_label()
    loader = TileLoader(use_heatmaps=True, augmentation=Augmentation(
        brightness=False, contrast=False, hue_saturation=False, flips=False, elastic=False, noise=True, noise_std=8.0))
    diffs = [out.astype(float) - image.numpy() for out, _ in augmented(loader, image, label, 20)]
    noisy = [d for d in diffs if np.abs(d).max() > 0]
    assert 3 <= len(noisy) <= 17  # fires with probability 0.5
    for d in noisy:
        assert 7.0 < d.std() < 9.0


def test_flips_move_image_and_label_together():
    image, label = tile_and_label()
    loader = TileLoader(use_heatmaps=True, augmentation=Augmentation(
        brightness=False, contrast=False, hue_saturation=False, flips=True, elastic=False))
    seen = set()
    for out, lab in augmented(loader, image, label, 20):
        bright = np.unravel_index(np.argmax(out[..., 0]), TILE)
        peak = np.unravel_index(np.argmax(lab[..., 0]), TILE)
        assert bright == peak
        seen.add(bright)
    assert len(seen) > 1


def test_logit_head_matches_sigmoid_head():
    features = tf.keras.Input((7, 7, 16))
    sigmoid = tf.keras.Model(features, heatmap_head_deep(features))
    logits_in = tf.keras.Input((7, 7, 16))
    logits = tf.keras.Model(logits_in, heatmap_head_deep(logits_in, output_activation=None))
    logits.set_weights(sigmoid.get_weights())  # same layout
    x = np.random.default_rng(0).normal(size=(2, 7, 7, 16)).astype(np.float32)
    assert sigmoid(x).shape == (2, 224, 224, 1)
    assert np.allclose(tf.sigmoid(logits(x)).numpy(), sigmoid(x).numpy(), atol=1e-6)
