import cv2
import numpy as np

# Limits for a colour fundus photograph. These are heuristics that keep
# obviously wrong inputs (screenshots, noise, faces, documents, grey or
# blank images) out of the pipeline. A trained image-quality / "is this a
# fundus" model (e.g. trained on EyeQ) should replace them for clinical use.
MIN_SIDE_PX = 256
MAX_SIDE_PX = 8000
FOV_AREA_RANGE = (0.20, 0.97)       # retina as a share of the frame
MIN_FOV_ROUNDNESS = 0.65            # retina area / its enclosing circle
MAX_SURROUND_LEVEL = 45             # grey level of the frame outside the retina
MIN_DARK_CORNERS = 3                # fundus photos have a dark surround
MIN_RED_GREEN_RATIO = 1.15          # retina is red-orange: R clearly above G
MAX_BLUE_GREEN_RATIO = 1.10
MIN_COLOUR_SATURATION = 40          # mean HSV saturation inside the retina
MAX_NOISE_SD = 12.0                 # high-frequency noise inside the retina (grey levels)
MIN_SHARPNESS = 1.5                 # Laplacian variance of the exposure-normalised green channel
BRIGHTNESS_RANGE = (35, 215)        # mean grey level inside the retina
MAX_SATURATED_SHARE = 0.20          # share of retina pixels with GREEN clipped at 250+
                                    # (red clips routinely in fundus photos, so it is not used)


def _reject(reason: str, **metrics) -> dict:
    return {"valid": False, "reason": reason, "checks": metrics}


def validate_image(image_bytes: bytes) -> dict:
    """
    Check that an upload is a usable colour fundus photograph.

    Checks, in order:
      1. Decodes as an image and has a sensible size.
      2. Has a retina-shaped field of view: a round bright region on a dark
         surround, covering a plausible share of the frame.
      3. Looks like a retina: red-orange colour, not grey or blue.
      4. Is not dominated by noise, not blurred, not too dark/bright.

    The previous version only checked blur, mean brightness and the
    centre region, so random noise was accepted and diagnosed.
    """
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        return _reject("Could not read image. Please upload a valid JPG or PNG fundus photo.")

    h, w = img.shape[:2]
    if min(h, w) < MIN_SIDE_PX:
        return _reject(f"Image is too small ({w}x{h}). Fundus photos need at least {MIN_SIDE_PX}px on the short side.")
    if max(h, w) > MAX_SIDE_PX:
        return _reject(f"Image is too large ({w}x{h}).")

    # Work at a fixed size so thresholds do not depend on resolution
    scale = 512.0 / max(h, w)
    small = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sh, sw = gray.shape

    # ---- 2. Field of view -------------------------------------------------
    c = max(4, min(sh, sw) // 16)
    corners = [gray[:c, :c], gray[:c, -c:], gray[-c:, :c], gray[-c:, -c:]]
    corner_levels = [float(np.median(p)) for p in corners]
    dark_corners = sum(1 for v in corner_levels if v <= MAX_SURROUND_LEVEL)
    if dark_corners < MIN_DARK_CORNERS:
        return _reject("This does not look like a fundus photo: no dark border around a round retina was found.",
                       dark_corners=dark_corners, corner_levels=[round(v, 1) for v in corner_levels])

    surround = float(np.median([v for v in corner_levels if v <= MAX_SURROUND_LEVEL]))
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thr = surround + max(10.0, 0.25 * (float(np.percentile(blurred, 75)) - surround))
    _, fov = cv2.threshold(blurred, thr, 255, cv2.THRESH_BINARY)
    fov = cv2.morphologyEx(fov, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    contours, _ = cv2.findContours(fov, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return _reject("No retina found in the image.")
    largest = max(contours, key=cv2.contourArea)
    fov = np.zeros_like(fov)
    cv2.drawContours(fov, [largest], -1, 255, -1)
    fov_area = float((fov > 0).sum())
    fov_share = fov_area / (sh * sw)
    (_, _), radius = cv2.minEnclosingCircle(largest)
    roundness = fov_area / (np.pi * radius ** 2) if radius > 0 else 0.0
    if not (FOV_AREA_RANGE[0] <= fov_share <= FOV_AREA_RANGE[1]):
        return _reject("The retina covers an implausible share of the image. Upload an uncropped fundus photo.",
                       fov_share=round(fov_share, 3))
    if roundness < MIN_FOV_ROUNDNESS:
        return _reject("The bright region is not round like a retina. Upload a fundus photo.",
                       fov_roundness=round(roundness, 3))

    inside = fov > 0
    b, g, r = [small[:, :, i][inside].astype(np.float32) for i in range(3)]
    mean_b, mean_g, mean_r = float(b.mean()), float(g.mean()), float(r.mean()) + 1e-6

    # ---- 3. Colour --------------------------------------------------------
    rg = mean_r / max(mean_g, 1e-6)
    bg_ratio = mean_b / max(mean_g, 1e-6)
    sat = float(cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1][inside].mean())
    if rg < MIN_RED_GREEN_RATIO or bg_ratio > MAX_BLUE_GREEN_RATIO or sat < MIN_COLOUR_SATURATION:
        return _reject("Colours do not match a colour fundus photo (expected a red-orange retina). "
                       "Red-free, infrared and greyscale images are not supported.",
                       red_green_ratio=round(rg, 2), blue_green_ratio=round(bg_ratio, 2),
                       saturation=round(sat, 1))

    # ---- 4. Exposure, noise, sharpness -------------------------------------
    brightness = float(gray[inside].mean())
    if brightness < BRIGHTNESS_RANGE[0]:
        return _reject("Image is too dark. Retake with correct flash/exposure.", brightness=round(brightness, 1))
    if brightness > BRIGHTNESS_RANGE[1]:
        return _reject("Image is overexposed. Retake with lower flash/exposure.", brightness=round(brightness, 1))
    saturated = float((small[:, :, 1][inside] >= 250).mean())
    if saturated > MAX_SATURATED_SHARE:
        return _reject("Large parts of the retina are washed out (over-exposed).", saturated_share=round(saturated, 3))

    green = small[:, :, 1].astype(np.float32)
    # Normalise exposure so a darker but sharp photo is not called blurry
    green_norm = green * (100.0 / max(mean_g, 1.0))
    inner = cv2.erode(fov, np.ones((9, 9), np.uint8)) > 0
    # Noise: residual after a small median filter (texture-free estimate)
    resid = green - cv2.medianBlur(small[:, :, 1], 3).astype(np.float32)
    noise_sd = float(1.4826 * np.median(np.abs(resid[inner])))
    if noise_sd > MAX_NOISE_SD:
        return _reject("Image is dominated by noise. Retake the photo.", noise_sd=round(noise_sd, 2))
    sharpness = float(cv2.Laplacian(cv2.GaussianBlur(green_norm, (3, 3), 0), cv2.CV_32F)[inner].var())
    if sharpness < MIN_SHARPNESS:
        return _reject(f"Image is too blurry (sharpness {sharpness:.1f}). Refocus and retake.",
                       sharpness=round(sharpness, 2))

    return {
        "valid": True,
        "reason": "Image accepted.",
        "blur_score": round(sharpness, 2),
        "brightness": round(brightness, 2),
        "checks": {
            "fov_share": round(fov_share, 3),
            "fov_roundness": round(roundness, 3),
            "red_green_ratio": round(rg, 2),
            "blue_green_ratio": round(bg_ratio, 2),
            "saturation": round(sat, 1),
            "noise_sd": round(noise_sd, 2),
            "sharpness": round(sharpness, 2),
        },
    }
