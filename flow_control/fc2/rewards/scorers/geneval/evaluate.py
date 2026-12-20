"""GenEval's rules on the host: which detections count, and how far they meet
a prompt's requirements. The actor supplies the detections and the colors."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, NamedTuple

import numpy as np
from einops import rearrange

from flow_control.fc2.runtime import Config

COLORS = (
    "red",
    "orange",
    "yellow",
    "green",
    "blue",
    "purple",
    "pink",
    "brown",
    "black",
    "white",
)


class Detection(NamedTuple):
    box: np.ndarray
    """`x1, y1, x2, y2` in pixels, then the confidence."""
    mask: np.ndarray
    """`[H, W]` bool at the image's size."""


type Detected = Mapping[str, Sequence[Detection]]
"""Objects per class name, most confident first."""

type Colors = Callable[[Sequence[Detection], str], list[str]]
"""The color of each given object of one class, each one of `COLORS`."""


class GenevalRules(Config):
    """GenEval metadata: `tag`, `include` requirements `{"class", "count",
    "color"?, "position"?: (relation, index of an earlier include)}` and
    `exclude` requirements `{"class", "count"}`. Relations are `left of`,
    `right of`, `above` and `below`."""

    scoring_mode: Literal["reward_server", "original"] = "reward_server"
    """How the soft score credits each requirement.

    - `"reward_server"`: as `yifan123/reward-server
      <https://github.com/yifan123/reward-server>`_. Exact counts, excludes
      left out of the score, and a full credit after every position check
      against a present target, passed or not. More widely used in practice.
    - `"original"`: the official GenEval verdict with a soft score. At least
      the count, of which the most confident are checked; excludes score, and
      a position scores whether it holds.
    """
    threshold: float = 0.3
    """Minimum confidence of a detection."""
    counting_threshold: float = 0.9
    """Minimum confidence for prompts tagged `counting`."""
    max_objects: int = 16
    """Most confident detections kept per class."""
    nms_threshold: float = 1.0
    """IoU from which a less confident box of the same class is dropped; 1 keeps all."""
    position_threshold: float = 0.1
    """Fraction of the two objects' summed sizes a relation must clear."""

    def detect(
        self,
        scores: np.ndarray,
        labels: np.ndarray,
        boxes: np.ndarray,
        masks: np.ndarray,
        classnames: Sequence[str],
        tag: str | None,
    ) -> dict[str, list[Detection]]:
        """Group a detector's instances (`[N]`, `[N]`, `[N, 4]`, `[N, H, W]`)
        by class name, after thresholds, `max_objects` and per-class NMS."""
        threshold = self.counting_threshold if tag == "counting" else self.threshold
        detected: dict[str, list[Detection]] = {}
        for index, name in enumerate(classnames):
            members = labels == index
            if not members.any():
                continue
            confidence, box, mask = scores[members], boxes[members], masks[members]
            order = np.argsort(confidence)[::-1]
            order = order[confidence[order] > threshold][: self.max_objects].tolist()
            objects: list[Detection] = []
            while order:
                best = order.pop(0)
                objects.append(
                    Detection(
                        np.concatenate([box[best], [confidence[best]]]), mask[best]
                    )
                )
                if self.nms_threshold < 1.0:
                    order = [
                        i
                        for i in order
                        if compute_iou(box[best], box[i]) < self.nms_threshold
                    ]
            if objects:
                detected[name] = objects
        return detected

    def evaluate(
        self, metadata: Mapping[str, Any], detected: Detected, colors: Colors
    ) -> tuple[bool, float]:
        """GenEval's strict verdict, and the mean of every credit clamped to
        `[0, 1]` (0 without any)."""
        correct = True
        rewards: list[float] = []
        groups: list[Sequence[Detection] | None] = []
        for req in metadata.get("include", ()):
            matched, credits = self.include(req, detected, groups, colors)
            correct = correct and matched
            rewards += credits
            groups.append(detected.get(req["class"], ()) if matched else None)
        for req in metadata.get("exclude", ()):
            absent = len(detected.get(req["class"], ())) < req["count"]
            correct = correct and absent
            if self.scoring_mode == "original":
                rewards.append(float(absent))
        score = sum(rewards) / len(rewards) if rewards else 0.0
        return correct, max(0.0, min(1.0, score))

    def include(
        self,
        req: Mapping[str, Any],
        detected: Detected,
        groups: Sequence[Sequence[Detection] | None],
        colors: Colors,
    ) -> tuple[bool, list[float]]:
        """Whether one include requirement holds, and its credits. `groups`
        holds the objects of each earlier include, None where it failed."""
        server = self.scoring_mode == "reward_server"
        count = req["count"]
        every = detected.get(req["class"], ())
        credit = 1 - abs(count - len(every)) / count
        rewards = [credit if server else max(0.0, credit)]
        if len(every) != count if server else len(every) < count:
            if "color" in req or "position" in req:
                rewards.append(0.0)
            return False, rewards
        found = every[:count]
        matched = True
        if "color" in req:
            hits = colors(found, req["class"]).count(req["color"])
            rewards.append(1 - abs(count - hits) / count)
            matched = hits == count
        if "position" in req and matched:
            relation, group = req["position"]
            target = groups[group]
            matched = target is not None and check_position(
                found, target, relation, self.position_threshold
            )
            rewards.append(float(matched))
            if server and target is not None and not matched:
                rewards.append(1.0)  # reward-server's credit after any check
        return matched, rewards


def check_position(
    objects: Sequence[Detection],
    targets: Sequence[Detection],
    relation: str,
    threshold: float,
) -> bool:
    """Every object stands in `relation` to every target."""
    return all(
        relation in relative_position(obj, target, threshold)
        for obj in objects
        for target in targets
    )


def compute_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two `x1, y1, x2, y2` boxes with inclusive pixel ends."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(x2 - x1 + 1, 0) * max(y2 - y1 + 1, 0)
    area_a = max(a[2] - a[0] + 1, 0) * max(a[3] - a[1] + 1, 0)
    area_b = max(b[2] - b[0] + 1, 0) * max(b[3] - b[1] + 1, 0)
    union = area_a + area_b - inter
    return float(inter / union) if union else 0.0


def relative_position(a: Detection, b: Detection, threshold: float) -> set[str]:
    """Where `a` lies relative to `b`, once each center offset clears
    `threshold` times the objects' summed size along it."""
    boxes = rearrange(
        np.array([a.box[:4], b.box[:4]]), "n (corner xy) -> n corner xy", xy=2
    )
    center_a, center_b = boxes.mean(axis=-2)
    size_a, size_b = np.abs(np.diff(boxes, axis=-2))[..., 0, :]
    offset = center_a - center_b
    slack = threshold * (size_a + size_b)
    revised = np.maximum(np.abs(offset) - slack, 0) * np.sign(offset)
    if np.all(np.abs(revised) < 1e-3):
        return set()
    dx, dy = revised / np.linalg.norm(offset)
    relations: set[str] = set()
    if dx < -0.5:
        relations.add("left of")
    if dx > 0.5:
        relations.add("right of")
    if dy < -0.5:
        relations.add("above")
    if dy > 0.5:
        relations.add("below")
    return relations


if __name__ == "__main__":
    from rich import print

    def obj(x1: float, y1: float, x2: float, y2: float, score: float) -> Detection:
        return Detection(
            np.array([x1, y1, x2, y2, score], np.float32), np.zeros((4, 4), bool)
        )

    # Two cats on the left, one dog on the right, one red and one blue car.
    detected = {
        "cat": [obj(0, 40, 20, 60, 0.9), obj(0, 70, 20, 90, 0.8)],
        "dog": [obj(70, 40, 100, 80, 0.95)],
        "car": [obj(40, 0, 60, 10, 0.7), obj(40, 90, 60, 100, 0.6)],
    }
    painted = {(40.0, 0.0): "red", (40.0, 90.0): "blue"}

    def colors(objects: Sequence[Detection], classname: str) -> list[str]:
        assert classname == "car", classname
        return [painted[(float(o.box[0]), float(o.box[1]))] for o in objects]

    def score(metadata: dict[str, Any], mode: str) -> tuple[bool, float]:
        rules = GenevalRules.model_validate({"scoring_mode": mode})
        return rules.evaluate(metadata, detected, colors)

    left = {"tag": "position", "include": [
        {"class": "dog", "count": 1},
        {"class": "cat", "count": 2, "position": ("left of", 0)},
    ]}  # fmt: skip
    right = {"tag": "position", "include": [
        {"class": "dog", "count": 1},
        {"class": "cat", "count": 2, "position": ("right of", 0)},
    ]}  # fmt: skip
    # A held position: dog 1, cats 1, position 1 in both modes.
    assert score(left, "reward_server") == (True, 1.0)
    assert score(left, "original") == (True, 1.0)
    # A failed one: reward-server adds a full credit after the 0, GenEval does not.
    assert score(right, "reward_server") == (False, 3 / 4)
    assert score(right, "original") == (False, 2 / 3)
    # Too few cars: a 0 for the unchecked color.
    red = {"tag": "colors", "include": [{"class": "car", "count": 3, "color": "red"}]}
    assert score(red, "reward_server") == (False, (1 - 1 / 3) / 2)
    # One car asked, two found: reward-server fails the count; GenEval checks the
    # most confident car's color, but the count credit stays 1 - |1 - 2| = 0.
    red = {"tag": "colors", "include": [{"class": "car", "count": 1, "color": "red"}]}
    assert score(red, "reward_server") == (False, 0.0)
    assert score(red, "original") == (True, 0.5)
    blue = {"tag": "colors", "include": [{"class": "car", "count": 1, "color": "blue"}]}
    assert score(blue, "original") == (False, 0.0)
    # Two cats where one is asked: reward-server's credit is 1 - |1 - 2| = 0 and
    # ignores the exclude; GenEval also credits the absent third cat.
    many = {"tag": "counting", "include": [{"class": "cat", "count": 1}],
            "exclude": [{"class": "cat", "count": 3}]}  # fmt: skip
    assert score(many, "reward_server") == (False, 0.0)
    assert score(many, "original") == (True, 0.5)
    # Three birds where one is asked: reward-server's credit goes to -1 and the
    # mean clamps to 0.
    birds = {"bird": [obj(0, 0, 1, 1, 0.9)] * 3}
    single = {"tag": "single_object", "include": [{"class": "bird", "count": 1}]}
    reward_server = GenevalRules()
    assert reward_server.include(single["include"][0], birds, [], colors) == (
        False,
        [-1.0],
    )
    assert reward_server.evaluate(single, birds, colors) == (False, 0.0)

    # Thresholds, the most confident first, NMS and the object cap.
    scores = np.array([0.5, 0.95, 0.2, 0.92, 0.6], np.float32)
    labels = np.array([0, 0, 0, 1, 0])
    boxes = np.array(
        [[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60], [20, 20, 30, 30], [30, 0, 40, 10]],
        np.float32,
    )  # fmt: skip
    masks = np.zeros((5, 4, 4), bool)

    def confidences(rules: GenevalRules, tag: str | None) -> dict[str, list[float]]:
        found = rules.detect(scores, labels, boxes, masks, ("cat", "dog"), tag)
        return {k: [round(float(o.box[4]), 2) for o in v] for k, v in found.items()}

    assert confidences(GenevalRules(), "single_object") == {
        "cat": [0.95, 0.6, 0.5],
        "dog": [0.92],
    }
    # The two overlapping cats have IoU 100 / 142.
    assert confidences(GenevalRules(nms_threshold=0.7), None)["cat"] == [0.95, 0.6]
    assert confidences(GenevalRules(nms_threshold=0.71), None)["cat"] == [
        0.95,
        0.6,
        0.5,
    ]
    assert confidences(GenevalRules(), "counting") == {"cat": [0.95], "dog": [0.92]}
    assert confidences(GenevalRules(max_objects=1), None)["cat"] == [0.95]
    print(
        "[green]geneval rules: detections, positions, colors, counts, excludes[/green]"
    )
