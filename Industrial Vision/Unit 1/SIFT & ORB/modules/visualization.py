import cv2


def to_gray(image):
    if image.ndim == 2:
        return image
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return gray


def match_distance(match):
    return match.distance


def draw_matches(reference_image, reference_keypoints, scene_image, scene_keypoints, matches, limit=40):
    ordered = sorted(matches, key=match_distance)
    selected = []

    for match in ordered:
        if len(selected) >= limit:
            break
        selected.append(match)

    picture = cv2.drawMatches(
        reference_image,
        reference_keypoints,
        scene_image,
        scene_keypoints,
        selected,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    return picture


def draw_detection(image, corners, label, color):
    result = image.copy()
    outline = corners.reshape(-1, 1, 2)
    cv2.polylines(result, [outline], True, color, 3)

    x_values = []
    y_values = []

    for point in outline:
        x_values.append(int(point[0][0]))
        y_values.append(int(point[0][1]))

    x = min(x_values)
    y = min(y_values)
    box_width = 12 + len(label) * 13

    cv2.rectangle(result, (x - 4, y - 30), (x + box_width, y - 4), color, -1)
    cv2.putText(result, label, (x + 2, y - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    return result
