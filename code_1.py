import sys
import cv2
import numpy as np
import pygame

SOURCE = sys.argv[1] if len(sys.argv) > 1 else "eyes.mp4"   # video or photo
COLS = 160                      # more = finer detail, but slower
CHARS = " .:-=+*#%@"            # dark -> bright
COLOR = (225, 210, 185)         # cream, like the video
INTRO = 0.001                     # seconds for particles to assemble
CELL_W, CELL_H = 7, 10          # size of one character on screen

def load_frames(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    grays = []
    while len(grays) < 600:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        rows = max(1, int(COLS * h / w * CELL_W / CELL_H))
        small = cv2.resize(frame, (COLS, rows), interpolation=cv2.INTER_AREA)
        grays.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    cap.release()
    if not grays:
        sys.exit(f"Could not read {path}")
    # one contrast range for the whole clip, so it doesn't flicker
    lo, hi = np.percentile(np.stack(grays), (2, 98))
    top = len(CHARS) - 1
    frames = [(np.clip((g - lo) / max(hi - lo, 1), 0, 1) * top).astype(int) for g in grays]
    return frames, fps

def main():
    frames, fps = load_frames(SOURCE)
    rows = frames[0].shape[0]
    W, H = COLS * CELL_W, rows * CELL_H

    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("ASCII eyes  (R = replay, Esc = quit)")
    font = pygame.font.SysFont("consolas,couriernew,monospace", CELL_H + 2, bold=True)
    glyphs = [font.render(c, True, COLOR) for c in CHARS]

    ys, xs = np.mgrid[0:rows, 0:COLS]
    home = np.stack([xs.ravel() * CELL_W, ys.ravel() * CELL_H], axis=1).astype(float)
    rng = np.random.default_rng()
    scatter = rng.uniform((0, 0), (W, H), home.shape)
    delay = rng.uniform(0, 0.4, len(home))

    clock = pygame.time.Clock()
    start = pygame.time.get_ticks()
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_r:
                start = pygame.time.get_ticks()

        t = (pygame.time.get_ticks() - start) / 1000
        idx = frames[int(t * fps) % len(frames)].ravel()

        p = np.clip((t / INTRO - delay) / 0.6, 0, 1)
        p = (1 - (1 - p) ** 3)[:, None]           # ease-out
        pos = scatter + (home - scatter) * p

        screen.fill((10, 8, 8))
        screen.blits([(glyphs[i], xy) for i, xy in zip(idx.tolist(), pos.tolist()) if i], False)
        pygame.display.flip()
        clock.tick(30)

if __name__ == "__main__":
    main()