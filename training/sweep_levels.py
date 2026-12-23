"""Short training of one level layout of the grid CNN, to rank them: python -m training.sweep_levels NAME[_30k]

Everything but the strides, channels, length and learning rate halvings is training/train_dsig.py. Trains into
training/runs/NAME; training/score_levels.py scores the result."""
import sys

from training import train_dsig as T

LAYOUTS = {                                     # strides, channels per level (finest first)
    "base":     ((3, 3, 2, 2),    (64, 128, 192, 192, 192)),
    # downsampling schedule
    "s9_2_2":   ((9, 2, 2),       (64, 192, 192, 192)),
    "s3_3_3":   ((3, 3, 3),       (64, 128, 192, 192)),
    "s3_3_222": ((3, 3, 2, 2, 2), (64, 128, 192, 192, 192, 192)),
    # more depth at one point per tile (stride 1), with and without coarser levels
    "t_1_2_2":  ((3, 3, 1, 2, 2), (64, 128, 192, 192, 192, 192)),
    "t_1_1":    ((3, 3, 1, 1),    (64, 128, 192, 192, 192)),
    # channels
    "c_128":    ((3, 3, 2, 2),    (64, 128, 128, 128, 128)),
    "c_384":    ((3, 3, 2, 2),    (64, 128, 384, 384, 384)),
    "c_grow":   ((3, 3, 2, 2),    (64, 128, 256, 384, 512)),
    "c_mid256": ((3, 3, 2, 2),    (64, 256, 256, 256, 256)),
    # channels of the full-resolution level
    "c_first32": ((3, 3, 2, 2),   (32, 128, 192, 192, 192)),
    "c_first96": ((3, 3, 2, 2),   (96, 128, 192, 192, 192)),
    # added after c_first96 came out best: one step wider, and a wider second level with it
    "c_first128": ((3, 3, 2, 2),  (128, 128, 192, 192, 192)),
    "c_96_192": ((3, 3, 2, 2),    (96, 192, 192, 192, 192)),
    # added after c_mid256 came out best: one step wider, and together with the wider first level
    "c_mid384": ((3, 3, 2, 2),    (64, 384, 384, 384, 384)),
    "c_96_256": ((3, 3, 2, 2),    (96, 256, 256, 256, 256)),
    "c_96_384": ((3, 3, 2, 2),    (96, 384, 384, 384, 384)),
}

if __name__ == "__main__":
    name = sys.argv[1]                          # LAYOUT: 10k steps; LAYOUT_30k: 30k steps, same schedule stretched
    T.STRIDES, T.DIMS = LAYOUTS[name.removesuffix("_30k")]
    T.EPOCHS, T.EPOCH_STEPS, T.VAL_DESIGNS = (30, 1000, 60) if name.endswith("_30k") else (10, 1000, 20)
    # fixed halvings: the plateau rule fires at random in a short run
    T.halve_lr = lambda epoch, *_: (epoch + 1) * 10 / T.EPOCHS in (5, 7, 8, 9)
    T.main(f"training/runs/{name}")
