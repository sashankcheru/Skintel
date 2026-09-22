import threading

# ── SAM STATE ─────────────────────────────────────────────────────────────────
class _SAMState:
    """Singleton SAM predictor — loaded once, reused for all calls.
    A lock serializes access: set_image() + predict() must run as one
    atomic unit, or two concurrent requests can interleave and one
    request's mask gets computed against another's image."""

    def __init__(self):
        self._predictor = None
        self._loaded    = False
        self._failed    = False
        self._lock      = threading.Lock()

    def load(self) -> bool:
        if self._loaded:
            return True
        if self._failed:
            return False
        if not os.path.exists(SAM_PATH):
            logger.info(
                f"SAM weights not found at {SAM_PATH} — using GrabCut fallback. "
                f"Download: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
            )
            self._failed = True
            return False
        try:
            import torch
            from segment_anything import sam_model_registry, SamPredictor
            device = "cuda" if torch.cuda.is_available() else "cpu"
            sam    = sam_model_registry["vit_b"](checkpoint=SAM_PATH)
            sam.to(device)
            self._predictor = SamPredictor(sam)
            self._loaded    = True
            logger.info(f"SAM ViT-B loaded on {device}")
            return True
        except Exception as exc:
            logger.warning(f"SAM load failed: {exc} — using GrabCut fallback")
            self._failed = True
            return False

    @property
    def predictor(self):
        return self._predictor

    @property
    def lock(self):
        return self._lock


_sam = _SAMState()


def _segment_sam(image_bgr: np.ndarray) -> np.ndarray | None:
    """
    SAM ViT-B with single centre-point prompt.
    set_image() + predict() run under a lock — see _SAMState docstring.
    """
    if not _sam.load():
        return None

    try:
        with _sam.lock:
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            _sam.predictor.set_image(image_rgb)

            h, w         = image_bgr.shape[:2]
            point_coords = np.array([[w // 2, h // 2]])
            point_labels = np.array([1])

            masks, scores, _ = _sam.predictor.predict(
                point_coords     = point_coords,
                point_labels     = point_labels,
                multimask_output = True,
            )

        best_mask = masks[np.argmax(scores)]
        binary    = (best_mask * 255).astype(np.uint8)

        logger.debug(f"SAM segmentation succeeded: score={scores.max():.3f}")
        return binary

    except Exception as exc:
        logger.warning(f"SAM predict failed: {exc} — falling back to GrabCut")
        return None