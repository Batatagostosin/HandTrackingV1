"""Webcam hand-tracking demo with drawing, erase, color, and particle gestures."""

from collections import deque
import random
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pathlib import Path
import urllib.request

MODEL_PATH = Path("hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

# MediaPipe landmark indexes for the five fingertips.
FINGERTIP_IDS = (4, 8, 12, 16, 20)
DRAW_CONFIRM_FRAMES = 3
DRAW_RELEASE_FRAMES = 3
# OpenCV uses BGR color order rather than RGB.
PALETTE = (
    ("Yellow", (0, 255, 255)),
    ("Magenta", (255, 0, 255)),
    ("Cyan", (255, 255, 0)),
    ("Spring green", (0, 255, 128)),
    ("Orange", (0, 128, 255)),
    ("Blue", (255, 128, 0)),
)


def is_finger_up(hand, tip_id, joint_id):
    """Return whether a fingertip is above its middle joint in the image."""
    return hand[tip_id].y < hand[joint_id].y


def classify_gesture(hand):
    """Classify a hand as color change, draw, erase, or ordinary tracking."""
    index_up = is_finger_up(hand, 8, 6)
    middle_up = is_finger_up(hand, 12, 10)
    ring_up = is_finger_up(hand, 16, 14)
    pinky_up = is_finger_up(hand, 20, 18)

    # Check the peace sign first so it is not mistaken for another action.
    if index_up and middle_up and not ring_up and not pinky_up:
        return "COLOR"
    if not any((index_up, middle_up, ring_up, pinky_up)):
        return "ERASE"
    if index_up and not middle_up and not ring_up and not pinky_up:
        return "DRAW"
    return "TRACK"


def stabilize_draw_gesture(
    label, gesture, draw_positions, start_frames, release_frames
):
    """Debounce drawing so brief tracking noise does not start or stop strokes."""
    if gesture == "DRAW":
        start_frames[label] = min(
            start_frames.get(label, 0) + 1,
            DRAW_CONFIRM_FRAMES,
        )
        release_frames.pop(label, None)
        if label not in draw_positions and start_frames[label] < DRAW_CONFIRM_FRAMES:
            return "TRACK"
    elif label in draw_positions and gesture == "TRACK":
        release_frames[label] = release_frames.get(label, 0) + 1
        if release_frames[label] < DRAW_RELEASE_FRAMES:
            return "DRAW"
        start_frames.pop(label, None)
        release_frames.pop(label, None)
    else:
        start_frames.pop(label, None)
        release_frames.pop(label, None)
    return gesture


def get_hand_label(result, hand_index):
    """Return MediaPipe's handedness label, or a numbered fallback."""
    if hand_index < len(result.handedness) and result.handedness[hand_index]:
        label = result.handedness[hand_index][0].category_name
        if label:
            return label
    return "Hand {}".format(hand_index + 1)


def emit_particles(particles, origin, color, count):
    """Add a small burst of colored particles at a screen position."""
    for _ in range(count):
        particles.append(
            [
                origin[0],
                origin[1],
                random.uniform(-2.5, 2.5),
                random.uniform(-3.0, -0.5),
                1.0,
                color,
            ]
        )


def update_particles(image, particles):
    """Move and draw active particles, returning only particles still alive."""
    active_particles = []
    for particle in particles:
        x, y, velocity_x, velocity_y, life, color = particle
        x += velocity_x
        y += velocity_y
        velocity_y += 0.12
        life -= 0.045
        if life > 0:
            radius = max(1, int(4 * life))
            cv2.circle(image, (int(x), int(y)), radius, color, -1, cv2.LINE_AA)
            active_particles.append(
                [x, y, velocity_x, velocity_y, life, color]
            )
    return active_particles


def main():
    """Run hand tracking, gesture controls, drawing, particles, and HUD."""
    # Download the model on first launch so it does not need to be bundled twice.
    if not MODEL_PATH.exists():
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

    # VIDEO mode requires a new, increasing timestamp for each camera frame.
    base_options = python.BaseOptions(
        model_asset_path=str(MODEL_PATH.resolve())
    )
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
    trails = {tip_id: deque(maxlen=25) for tip_id in FINGERTIP_IDS}
    draw_positions = {}
    particles = []
    color_index = 0
    color_gesture_hands = set()
    last_particle_time = {}
    draw_start_frames = {}
    draw_release_frames = {}

    # Request a smaller camera frame to reduce the amount of work per update.
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    start_ms = int(time.monotonic() * 1000)
    last_frame_time = time.perf_counter()
    fps = 0.0

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            canvas = None
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break

                frame = cv2.flip(frame, 1)
                height, width, _ = frame.shape
                # Keep the drawing surface aligned with the current camera frame.
                if canvas is None or canvas.shape != frame.shape:
                    canvas = frame.copy()
                    canvas[:] = 0

                # Smooth the displayed FPS so it is easier to read.
                now = time.perf_counter()
                elapsed = now - last_frame_time
                last_frame_time = now
                if elapsed > 0:
                    instant_fps = 1.0 / elapsed
                    fps = instant_fps if fps == 0 else fps * 0.9 + instant_fps * 0.1

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = int(time.monotonic() * 1000) - start_ms
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                # Detect each hand's pose and update its drawing or erase action.
                active_tips = set()
                current_color_hands = set()
                visible_hands = set()
                active_draw_positions = {}
                hand_hud = []
                for hand_index, hand in enumerate(result.hand_landmarks or []):
                    label = get_hand_label(result, hand_index)
                    visible_hands.add(label)
                    coords = {}
                    for tip_id in FINGERTIP_IDS:
                        landmark = hand[tip_id]
                        point = (int(landmark.x * width), int(landmark.y * height))
                        coords[tip_id] = point
                        trails[tip_id].append(point)
                        active_tips.add(tip_id)

                    index_tip = coords[8]
                    gesture = classify_gesture(hand)
                    gesture = stabilize_draw_gesture(
                        label,
                        gesture,
                        draw_positions,
                        draw_start_frames,
                        draw_release_frames,
                    )

                    if gesture == "COLOR":
                        current_color_hands.add(label)
                        # Cycle only when the peace sign first appears, not every frame.
                        if label not in color_gesture_hands:
                            color_index = (color_index + 1) % len(PALETTE)
                            color_name, color = PALETTE[color_index]
                            palm = (
                                int(hand[0].x * width),
                                int(hand[0].y * height),
                            )
                            emit_particles(particles, palm, color, 12)
                    else:
                        color_name, color = PALETTE[color_index]

                    palm = (
                        int(hand[0].x * width),
                        int(hand[0].y * height),
                    )
                    if gesture == "DRAW":
                        previous = draw_positions.get(label)
                        draw_point = index_tip
                        if previous is None:
                            cv2.circle(canvas, draw_point, 2, color, -1, cv2.LINE_AA)
                        else:
                            # Lightly smooth the cursor to reduce jitter without much lag.
                            draw_point = (
                                int(previous[0] * 0.45 + index_tip[0] * 0.55),
                                int(previous[1] * 0.45 + index_tip[1] * 0.55),
                            )
                            cv2.line(
                                canvas, previous, draw_point, color, 3, cv2.LINE_AA
                            )
                        active_draw_positions[label] = draw_point

                        last_emit = last_particle_time.get(label, 0.0)
                        if now - last_emit >= 0.075:
                            emit_particles(particles, index_tip, color, 3)
                            last_particle_time[label] = now

                    if gesture == "ERASE":
                        cv2.circle(canvas, palm, 55, (0, 0, 0), -1, cv2.LINE_8)

                    hand_hud.append((label, gesture, palm))

                draw_positions = active_draw_positions
                color_gesture_hands = current_color_hands
                draw_start_frames = {
                    label: count
                    for label, count in draw_start_frames.items()
                    if label in visible_hands
                }
                draw_release_frames = {
                    label: count
                    for label, count in draw_release_frames.items()
                    if label in visible_hands
                }
                # Let inactive fingertip trails shrink away gradually.
                for tip_id, points in trails.items():
                    if tip_id not in active_tips and points:
                        points.popleft()

                # Hide decorative effects while painting so strokes stay easy to follow.
                overlay = frame.copy()
                color_name, color = PALETTE[color_index]
                if draw_positions:
                    for point in draw_positions.values():
                        cv2.circle(overlay, point, 7, (255, 255, 255), 2, cv2.LINE_AA)
                        cv2.circle(overlay, point, 3, color, -1, cv2.LINE_AA)
                    # Advance particles off-screen so they do not pile up during drawing.
                    particles = update_particles(frame.copy(), particles)
                else:
                    for points in trails.values():
                        points = list(points)
                        for point_index in range(1, len(points)):
                            thickness = max(
                                1, int((point_index / len(points)) * 4)
                            )
                            cv2.line(
                                overlay,
                                points[point_index - 1],
                                points[point_index],
                                color,
                                thickness,
                                cv2.LINE_AA,
                            )
                        if points:
                            cv2.circle(
                                overlay,
                                points[-1],
                                6,
                                (255, 255, 255),
                                -1,
                                cv2.LINE_AA,
                            )

                    particles = update_particles(overlay, particles)
                output = cv2.addWeighted(overlay, 0.85, frame, 0.15, 0)
                # Composite only painted canvas pixels so the rest stays transparent.
                canvas_mask = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
                canvas_layer = cv2.addWeighted(canvas, 0.85, output, 0.15, 0)
                output = cv2.copyTo(canvas_layer, canvas_mask, output)

                for label, gesture, palm in hand_hud:
                    cv2.putText(
                        output,
                        "{}: {}".format(label, gesture),
                        (palm[0] + 8, palm[1] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
                cv2.putText(
                    output,
                    "FPS: {:.1f}  Color: {}".format(fps, color_name),
                    (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    output,
                    "Point: draw | Fist: erase | Peace sign: change color | Q: quit",
                    (12, height - 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.43,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                cv2.imshow("Hand Effects", output)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        # Release camera/window resources even if tracking raises an error.
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
