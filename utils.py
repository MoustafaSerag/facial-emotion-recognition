
import cv2
import mediapipe as mp
import numpy as np

face_mesh_solution = mp.solutions.face_mesh

face_mesh_for_video = face_mesh_solution.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

face_mesh_for_images = face_mesh_solution.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
)


def get_face_landmarks(image, draw=False, static_image_mode=False):
    """
    Finds a face in the image and returns its landmarks plus a
    bounding box around it.

    Returns (None, None) if no face was found.
    landmarks is a flat list of 1434 numbers (478 points, x/y/z each).
    bounding_box is (left, top, right, bottom) in pixels.
    """

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    if static_image_mode:
        detection_result = face_mesh_for_images.process(image_rgb)
    else:
        detection_result = face_mesh_for_video.process(image_rgb)

    if not detection_result.multi_face_landmarks:
        return None, None

    detected_face = detection_result.multi_face_landmarks[0]

    frame_height, frame_width = image.shape[:2]

    landmark_x_values = []
    landmark_y_values = []
    landmark_z_values = []

    pixel_x_positions = []
    pixel_y_positions = []

    for landmark_point in detected_face.landmark:
        landmark_x_values.append(landmark_point.x)
        landmark_y_values.append(landmark_point.y)
        landmark_z_values.append(landmark_point.z)

        pixel_x_positions.append(int(landmark_point.x * frame_width))
        pixel_y_positions.append(int(landmark_point.y * frame_height))

    smallest_x = min(landmark_x_values)
    smallest_y = min(landmark_y_values)
    smallest_z = min(landmark_z_values)

    landmarks = []
    for x_value, y_value, z_value in zip(landmark_x_values, landmark_y_values, landmark_z_values):
        landmarks.extend([
            x_value - smallest_x,
            y_value - smallest_y,
            z_value - smallest_z,
        ])

    box_left = max(min(pixel_x_positions), 0)
    box_top = max(min(pixel_y_positions), 0)
    box_right = min(max(pixel_x_positions), frame_width - 1)
    box_bottom = min(max(pixel_y_positions), frame_height - 1)

    bounding_box = (box_left, box_top, box_right, box_bottom)

    if draw:
        mp.solutions.drawing_utils.draw_landmarks(
            image=image,
            landmark_list=detected_face,
            connections=face_mesh_solution.FACEMESH_CONTOURS,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp.solutions.drawing_styles.get_default_face_mesh_contours_style(),
        )

    return landmarks, bounding_box


def normalize_landmarks(landmarks):
    """
    Squashes the landmark numbers into a 0-1 range. Without this, a
    face that's closer to the camera (so the numbers span a wider
    range) would look completely different to the model than the same
    expression further away. This makes the model care about the shape
    of the expression, not the size of the face on screen.
    """

    landmarks_array = np.asarray(landmarks, dtype=np.float32)
    landmarks_array -= landmarks_array.min()

    largest_value = landmarks_array.max()
    if largest_value != 0:
        landmarks_array /= largest_value

    return landmarks_array.tolist()


def draw_bbox(image, bounding_box, color=(0, 255, 0), thickness=2):
    box_left, box_top, box_right, box_bottom = bounding_box
    cv2.rectangle(image, (box_left, box_top), (box_right, box_bottom), color, thickness)


def draw_text(image, text, position, color=(255, 255, 255), scale=0.8, thickness=2):
    cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_corner_box(image, bounding_box, color=(0, 255, 0), corner_length=25, thickness=3):
    """
    Draws just the four corners of a box (like a sci-fi targeting
    reticle) instead of a full rectangle. Reads as a lot more polished
    than a plain box around the face.
    """

    box_left, box_top, box_right, box_bottom = bounding_box

    cv2.line(image, (box_left, box_top), (box_left + corner_length, box_top), color, thickness, cv2.LINE_AA)
    cv2.line(image, (box_left, box_top), (box_left, box_top + corner_length), color, thickness, cv2.LINE_AA)

    cv2.line(image, (box_right, box_top), (box_right - corner_length, box_top), color, thickness, cv2.LINE_AA)
    cv2.line(image, (box_right, box_top), (box_right, box_top + corner_length), color, thickness, cv2.LINE_AA)

    cv2.line(image, (box_left, box_bottom), (box_left + corner_length, box_bottom), color, thickness, cv2.LINE_AA)
    cv2.line(image, (box_left, box_bottom), (box_left, box_bottom - corner_length), color, thickness, cv2.LINE_AA)

    cv2.line(image, (box_right, box_bottom), (box_right - corner_length, box_bottom), color, thickness, cv2.LINE_AA)
    cv2.line(image, (box_right, box_bottom), (box_right, box_bottom - corner_length), color, thickness, cv2.LINE_AA)


def draw_glow_box(image, bounding_box, color=(0, 255, 0), thickness=1, layer_count=4):
    """
    Stacks several faded rectangles around the box to fake a soft glow
    in the emotion's color.
    """

    overlay_image = image.copy()
    box_left, box_top, box_right, box_bottom = bounding_box

    for layer_index in range(layer_count, 0, -1):
        padding = layer_index * 4
        opacity = 0.10 * (layer_count - layer_index + 1) / layer_count

        cv2.rectangle(
            overlay_image,
            (box_left - padding, box_top - padding),
            (box_right + padding, box_bottom + padding),
            color,
            thickness,
        )
        cv2.addWeighted(overlay_image, opacity, image, 1 - opacity, 0, image)


def draw_glass_panel(image, top_left_position, panel_size, opacity=0.55, color=(20, 20, 20), corner_radius=14):
    """
    Draws a semi-transparent, rounded-corner panel to put text on top
    of, so labels stay readable even over a busy background.
    """

    panel_x, panel_y = top_left_position
    panel_width, panel_height = panel_size
    overlay_image = image.copy()

    cv2.rectangle(overlay_image, (panel_x + corner_radius, panel_y), (panel_x + panel_width - corner_radius, panel_y + panel_height), color, -1)
    cv2.rectangle(overlay_image, (panel_x, panel_y + corner_radius), (panel_x + panel_width, panel_y + panel_height - corner_radius), color, -1)

    corner_centers = [
        (panel_x + corner_radius, panel_y + corner_radius),
        (panel_x + panel_width - corner_radius, panel_y + corner_radius),
        (panel_x + corner_radius, panel_y + panel_height - corner_radius),
        (panel_x + panel_width - corner_radius, panel_y + panel_height - corner_radius),
    ]
    for corner_x, corner_y in corner_centers:
        cv2.circle(overlay_image, (corner_x, corner_y), corner_radius, color, -1)

    cv2.addWeighted(overlay_image, opacity, image, 1 - opacity, 0, image)


def draw_confidence_bar(image, top_left_position, bar_width, bar_height, confidence_percent, color=(0, 255, 0)):
    """Horizontal progress bar showing how confident the model is (0-100)."""

    bar_x, bar_y = top_left_position

    cv2.rectangle(image, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (70, 70, 70), -1)

    filled_width = int(bar_width * max(0.0, min(confidence_percent, 100.0)) / 100.0)
    cv2.rectangle(image, (bar_x, bar_y), (bar_x + filled_width, bar_y + bar_height), color, -1)
    cv2.rectangle(image, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (255, 255, 255), 1)


def draw_emotion_timeline(image, emotion_history, color_lookup, top_left_position, dot_radius=6, gap_between_dots=16):
    """
    Draws a row of colored dots, one per recent frame's detected
    emotion, so you get a quick "mood over the last few seconds" strip.
    """

    start_x, start_y = top_left_position

    for dot_index, emotion_name in enumerate(emotion_history):
        dot_color = color_lookup.get(emotion_name, (200, 200, 200))
        dot_center = (start_x + dot_index * gap_between_dots, start_y)

        cv2.circle(image, dot_center, dot_radius, dot_color, -1)
        cv2.circle(image, dot_center, dot_radius, (255, 255, 255), 1)