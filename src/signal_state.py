"""Experimental signal appearance estimates. Templates sampled from pitts1, frames 240 and 680."""
import cv2
import numpy as np

WALK = [
    "........##..",
    ".......###..",
    "......##....",
    ".....###....",
    "..#######...",
    "..#######...",
    ".#########..",
    ".##########.",
    ".######..###",
    "...####....#",
    "...####.....",
    "...#####....",
    "..######....",
    "..###.##....",
    "..##..###...",
    ".###..###...",
    ".###..###...",
    ".##....##...",
    "###....##...",
    "##.....##...",
]

HAND = [
    ".....#......",
    ".....##.....",
    "...#####....",
    "...#####....",
    ".#.#####....",
    ".#######....",
    ".#######....",
    ".########...",
    ".########.##",
    ".###########",
    ".##########.",
    "###########.",
    ".##########.",
    ".#########..",
    ".########...",
    ".#######....",
    ".#######....",
    ".#######....",
    ".#######....",
    "..######....",
]

TEMPLATES = {name: np.array([list(row) for row in rows]) == "#"
             for name, rows in (("white walking person", WALK), ("orange hand", HAND))}


def classify_signal(crop):
    if crop.size == 0 or min(crop.shape[:2]) < 10:
        return "unreadable"
    height, width = crop.shape[:2]
    h, s, v = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    if np.mean(v < 115) < 0.25:
        return "unreadable"
    red = (h < 15) | (h > 168)
    masks = {"white": (s < 65) & (v > 150),
             "red": red & (s > 100) & (v > 125),
             "yellow": (h >= 15) & (h <= 35) & (s > 110) & (v > 155),
             "green": (h > 35) & (h < 98) & (s > 85) & (v > 115)}
    candidates = set()
    for color, mask in masks.items():
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
        for index, (x, y, w, ht, area) in enumerate(stats[1:], start=1):
            if x == 0 or y == 0 or x+w >= width or y+ht >= height or area < 12:
                continue
            shape = labels[y:y+ht, x:x+w] == index
            if 0.32 <= w/ht <= 0.88 and ht >= max(12, height*0.26) and 0.5 < width/height < 2:
                symbol = {"white": "white walking person", "red": "orange hand",
                          "yellow": "orange hand"}.get(color)
                if symbol:
                    small = cv2.resize(shape.astype("uint8"), (12, 20), interpolation=cv2.INTER_NEAREST)>0
                    template = TEMPLATES[symbol]
                    if (small & template).sum() / (small | template).sum() >= 0.78:
                        candidates.add(symbol)
            if color == "white" or not (0.67 < w/ht < 1.5 and 0.55 < area/(w*ht) < 0.94):
                continue
            # Only accept round lamps in the expected slot of a vertical housing.
            slot = (y+ht/2)/height
            low, high = {"red": (0.06,0.35), "yellow": (0.36,0.65), "green": (0.65,0.94)}[color]
            if height > 1.65*width and w >= width*0.17 and low < slot < high and 0.2 < (x+w/2)/width < 0.8:
                candidates.add(color+" lamp")
    return candidates.pop() if len(candidates)==1 else "unreadable"


def read_countdown(crop):
    """Read two distinct amber seven-segment digits on the right of a full signal head."""
    height, width = crop.shape[:2]
    if height < 35 or not 0.78 < width / height < 1.7:
        return None
    h, s, v = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    if np.mean(v < 115) < 0.3:
        return None
    mask = ((h < 18) | (h > 170)) & (s > 110) & (v > 120)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    digits = sorted((x, y, w, ht, i) for i, (x, y, w, ht, _) in enumerate(stats[1:], 1)
                    if x >= 0.45 * width and ht >= max(16, height * 0.32))
    if len(digits) != 2:
        return None
    left, right = digits
    if (min(left[3], right[3]) < 0.82 * max(left[3], right[3])
            or abs(left[1] - right[1]) > 0.13 * left[3]
            or not -1 <= right[0] - left[0] - left[2] <= 0.55 * left[3]):
        return None
    patterns = ["1110111","0010010","1011101","1011011","0111010",
                "1101011","1101111","1010010","1111111","1111011"]
    number = 0
    for x, y, w, ht, index in digits:
        if x+w >= width or y == 0 or y+ht >= height:
            return None
        glyph = labels[y:y+ht, x:x+w] == index
        if w/ht < 0.24 and glyph.mean() > 0.48:
            digit = 1
        elif 0.24 <= w/ht <= 0.7:
            norm = cv2.resize(glyph.astype("float32"), (16, 32), interpolation=cv2.INTER_AREA)
            zones = [(0,6,4,12),(6,13,0,5),(6,13,11,16),(13,19,4,12),
                     (20,27,0,5),(20,27,11,16),(26,32,4,12)]
            levels = [norm[a:b,c:d].mean() for a,b,c,d in zones]
            for segment in (0, 3, 6):
                a,b,c,d = zones[segment]
                levels[segment] = norm[a:b,c:d].mean(axis=1).max()
            if any(0.18 < level < 0.36 for level in levels):
                return None
            pattern = "".join("1" if level >= 0.36 else "0" for level in levels)
            if pattern not in patterns or pattern == patterns[1]:
                return None
            digit = patterns.index(pattern)
        else:
            return None
        number = 10 * number + digit
    return number


class CountdownHistory:
    """Confirm the same reading across three overlapping detections; never fill a missed read."""
    def __init__(self):
        self.previous = []

    def update(self, detections):
        current = []
        for item in detections:
            value = item.get("countdown_seconds")
            if value is None:
                continue
            a = item["box"]
            matches = []
            for b, old_value, count in self.previous:
                overlap = max(0,min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
                union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1])-overlap
                if union > 0 and overlap/union >= 0.6 and old_value == value:
                    matches.append(count)
            count = matches[0]+1 if len(matches)==1 else 1
            current.append((a,value,count))
            if count < 3:
                item["countdown_seconds"] = None
            elif item["signal_state"] == "unreadable":
                item["signal_state"] = "countdown display"
        self.previous = current


def signal_detections(result, frame, history=None):
    detections = []
    for x, y, right, bottom, score, cls in result.boxes.data.cpu().tolist():
        name = result.names[int(cls)]
        item = {"class": name, "confidence": score, "box": [x,y,right,bottom]}
        if name == "traffic light":
            crop = frame[max(0,int(y)):int(bottom), max(0,int(x)):int(right)]
            item["signal_state"] = classify_signal(crop)
            item["countdown_seconds"] = (read_countdown(crop)
                                         if item["signal_state"] in ("orange hand", "unreadable") else None)
            if history is None:
                item["countdown_seconds"] = None
        detections.append(item)
    if history is not None:
        history.update(detections)
    return detections


def crossing_focus(detections, width, direction):
    """Return a visual candidate only when one signal head occupies the requested third."""
    sector = {"left": 0, "ahead": 1, "right": 2}[direction]
    nearby = [d for d in detections if "signal_state" in d and
              min(2, int(3 * (d["box"][0] + d["box"][2]) / (2 * width))) == sector]
    selected = None
    status = "no readable pedestrian signal"
    if len(nearby) > 1:
        status = "multiple signal heads"
    elif nearby and nearby[0]["signal_state"] in ("white walking person", "orange hand", "countdown display"):
        selected = nearby[0]
        status = selected["signal_state"]
    for d in detections:
        if "signal_state" in d:
            d["crossing_candidate"] = d is selected
    return status


def draw_detections(result, detections, focus_text=None):
    from ultralytics.utils.plotting import Annotator, colors
    painter = Annotator(result.orig_img.copy(), line_width=2)
    for item, cls in zip(detections, result.boxes.cls.tolist()):
        if item.get("crossing_candidate") is False:
            continue
        label = item.get("signal_state", item["class"])
        if label == "unreadable":
            label = "signal unclear"
        if item.get("countdown_seconds") is not None:
            label += f" {item['countdown_seconds']} s"
        painter.box_label(item["box"], label, color=colors(int(cls), True))
    frame = painter.result()
    if focus_text:
        cv2.putText(frame, focus_text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,0,0), 4)
        cv2.putText(frame, focus_text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 1)
    return frame
