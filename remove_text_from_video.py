import cv2, numpy as np
from moviepy.video.io.VideoFileClip import VideoFileClip
from moviepy.video.VideoClip import VideoClip

VIDEO = "/root/.claude/uploads/89e2e594-3d48-5a3b-8819-f2c70736fa31/a84326b9-Download_20.mp4"
OUTPUT = "/tmp/claude-0/-home-user-openclaw/89e2e594-3d48-5a3b-8819-f2c70736fa31/scratchpad/output_clean.mp4"
W, H = 576, 1024

# --- Mask builders ---

def wall_mask(frame_bgr, x1, y1, x2, y2):
    """Morphological background-diff detection for cream wall."""
    roi = frame_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    bg = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
    diff = gray.astype(int) - bg.astype(int)
    text_mask = ((diff > 22) | (diff < -18)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    text_mask = cv2.dilate(text_mask, k, iterations=1)
    full = np.zeros((H, W), dtype=np.uint8)
    full[y1:y2, x1:x2] = text_mask
    return full

def floor_mask(frame_bgr, x1, y1, x2, y2):
    """Absolute brightness threshold for dark wood floor."""
    roi = frame_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    S, V = hsv[:,:,1], hsv[:,:,2]
    text_mask = (gray > 190).astype(np.uint8) * 255
    colored = ((S > 60) & (V > 80)).astype(np.uint8) * 255
    text_mask = cv2.bitwise_or(text_mask, colored)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    text_mask = cv2.dilate(text_mask, k, iterations=1)
    full = np.zeros((H, W), dtype=np.uint8)
    full[y1:y2, x1:x2] = text_mask
    return full

def sofa_mask(frame_bgr, x1, y1, x2, y2):
    """Two-pass: detect white cores + 1px dilation, filter small blobs."""
    roi = frame_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    S, V = hsv[:,:,1], hsv[:,:,2]
    white = (gray > 226).astype(np.uint8) * 255
    colored = ((S > 70) & (V > 120)).astype(np.uint8) * 255
    combined = cv2.bitwise_or(white, colored)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    combined = cv2.dilate(combined, k, iterations=1)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(combined)
    clean = np.zeros_like(combined)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= 50:
            clean[labels == i] = 255
    full = np.zeros((H, W), dtype=np.uint8)
    full[y1:y2, x1:x2] = clean
    return full

def tiktok_mask(frame_bgr):
    """TikTok watermark at bottom-right."""
    roi = frame_bgr[708:820, 358:576]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    S, V = hsv[:,:,1], hsv[:,:,2]
    combined = cv2.bitwise_or(
        (gray > 60).astype(np.uint8) * 255,
        ((S > 60) & (V > 80)).astype(np.uint8) * 255
    )
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    combined = cv2.dilate(combined, k, iterations=1)
    full = np.zeros((H, W), dtype=np.uint8)
    full[708:820, 358:576] = combined
    return full

# --- Per-frame processor ---

def process_frame(t, frame_rgb):
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    mask = np.zeros((H, W), dtype=np.uint8)

    if t < 6.5:
        # Wall segment: two text blocks
        mask = cv2.bitwise_or(mask, wall_mask(frame_bgr, 190, 148, 576, 425))
        mask = cv2.bitwise_or(mask, wall_mask(frame_bgr, 0, 483, 200, 578))
    else:
        if t < 8.0:
            # Floor segment
            mask = cv2.bitwise_or(mask, floor_mask(frame_bgr, 245, 185, 576, 415))
        elif t < 12.0:
            # Sofa, upper text region
            mask = cv2.bitwise_or(mask, sofa_mask(frame_bgr, 115, 138, 455, 333))
        else:
            # Sofa, lower text region
            mask = cv2.bitwise_or(mask, sofa_mask(frame_bgr, 100, 230, 465, 342))
        # TikTok watermark present in all post-6.5s frames
        mask = cv2.bitwise_or(mask, tiktok_mask(frame_bgr))

    if mask.max() == 0:
        return frame_rgb

    if t < 6.5:
        result = cv2.inpaint(frame_bgr, mask, inpaintRadius=6, flags=cv2.INPAINT_TELEA)
    elif t < 8.0:
        result = cv2.inpaint(frame_bgr, mask, inpaintRadius=8, flags=cv2.INPAINT_TELEA)
    else:
        # Sofa: tight mask, small radius preserves texture
        result = cv2.inpaint(frame_bgr, mask, inpaintRadius=6, flags=cv2.INPAINT_TELEA)

    return cv2.cvtColor(result, cv2.COLOR_BGR2RGB)

# --- Build output video ---

print("Loading video...")
clip = VideoFileClip(VIDEO)
duration = clip.duration
fps = clip.fps
print(f"Duration: {duration:.2f}s, FPS: {fps}, Size: {clip.size}")

frame_count = [0]

def make_frame(t):
    rgb = clip.get_frame(t)
    result = process_frame(t, rgb.astype(np.uint8))
    frame_count[0] += 1
    if frame_count[0] % 30 == 0:
        print(f"  Frame {frame_count[0]}, t={t:.2f}s")
    return result

print("Processing frames...")
out_clip = VideoClip(make_frame, duration=duration)
out_clip = out_clip.with_fps(fps)

print("Writing output...")
out_clip.write_videofile(
    OUTPUT,
    codec='libx264',
    audio=False,
    ffmpeg_params=['-crf', '18', '-preset', 'fast'],
    logger=None
)

# Add audio from original
print("Adding audio...")
from moviepy.audio.io.AudioFileClip import AudioFileClip
if clip.audio is not None:
    final = VideoFileClip(OUTPUT).with_audio(clip.audio)
    final_path = OUTPUT.replace('.mp4', '_audio.mp4')
    final.write_videofile(
        final_path,
        codec='libx264',
        audio_codec='aac',
        ffmpeg_params=['-crf', '18', '-preset', 'fast'],
        logger=None
    )
    print(f"Final video with audio: {final_path}")
else:
    print("No audio in source.")
    final_path = OUTPUT

clip.close()
print(f"Done! Output: {final_path}")
