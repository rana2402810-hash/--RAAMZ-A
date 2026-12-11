import os
import cv2
import numpy as np
import pywt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flask import Flask, request, jsonify, send_from_directory
from io import BytesIO
import base64

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Store uploaded image in memory
current_image = None


# ==========================================
# DISPLAY HTML, CSS AND JAVASCRIPT
# ==========================================

@app.route("/")
def home():
    return send_from_directory(BASE_DIR, "main.html")


@app.route("/style.css")
def css():
    return send_from_directory(BASE_DIR, "style.css")


@app.route("/script.js")
def javascript():
    return send_from_directory(BASE_DIR, "script.js")


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def image_to_base64(image):
    success, buffer = cv2.imencode(".png", image)

    if not success:
        raise ValueError("Could not encode image.")

    encoded = base64.b64encode(buffer).decode("utf-8")
    return "data:image/png;base64," + encoded


def plot_to_base64():
    buffer = BytesIO()
    plt.tight_layout()
    plt.savefig(buffer, format="png", bbox_inches="tight")
    plt.close()
    buffer.seek(0)

    encoded = base64.b64encode(buffer.read()).decode("utf-8")
    return "data:image/png;base64," + encoded


def make_image(title, image):
    return {
        "title": title,
        "image": image_to_base64(image)
    }


def make_plot(title, plot):
    return {
        "title": title,
        "image": plot
    }


# ==========================================
# UPLOAD IMAGE
# ==========================================

@app.route("/api/upload", methods=["POST"])
def upload_image():
    global current_image

    if "image" not in request.files:
        return jsonify({"error": "No image selected."}), 400

    file = request.files["image"]

    if not file.filename:
        return jsonify({"error": "Invalid file."}), 400

    data = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if img is None:
        return jsonify({"error": "Could not read image."}), 400

    current_image = img

    return jsonify({
        "message": "Image uploaded successfully.",
        "image": image_to_base64(img)
    })


# ==========================================
# MAIN PROCESSING API
# ==========================================

@app.route("/api/run", methods=["POST"])
def run_processing():

    if current_image is None:
        return jsonify({"error": "Upload an image first."}), 400

    try:
        payload = request.json
        action = payload.get("action")
        img = current_image.copy()

        # ======================================
        # SECTION 04 - DIGITAL IMAGES
        # ======================================

        if action == "original":
            return jsonify({
                "results": [make_image("Original Image", img)]
            })

        elif action == "grayscale":
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            return jsonify({
                "results": [
                    make_image("Grayscale", gray)
                ]
            })

        elif action in ["binary", "binary100", "rotate90",
                        "rotate180", "resize300", "resize150"]:

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            if action == "binary":
                _, result = cv2.threshold(
                    gray, 127, 255, cv2.THRESH_BINARY
                )
                title = "Binary Threshold (127)"

            elif action == "binary100":
                _, result = cv2.threshold(
                    gray, 100, 255, cv2.THRESH_BINARY
                )
                title = "Binary Threshold (100)"

            elif action == "rotate90":
                result = cv2.rotate(
                    img, cv2.ROTATE_90_CLOCKWISE
                )
                title = "Rotate 90 Degrees"

            elif action == "rotate180":
                result = cv2.rotate(
                    img, cv2.ROTATE_180
                )
                title = "Rotate 180 Degrees"

            elif action == "resize300":
                result = cv2.resize(img, (300, 300))
                title = "Resize 300 x 300"

            else:
                result = cv2.resize(img, (150, 150))
                title = "Resize 150 x 150"

            return jsonify({
                "results": [make_image(title, result)]
            })

        # ======================================
        # SECTION 05 - IMAGE HISTOGRAM
        # ======================================

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        if action == "pltHist":

            plt.figure(figsize=(8, 4))
            plt.hist(gray.ravel(), bins=256, range=(0, 256))
            plt.title("plt.hist")
            plt.xlabel("Pixel intensity (0-255)")
            plt.ylabel("Number of pixels")

            result = plot_to_base64()

            return jsonify({
                "results": [make_plot("Matplotlib Histogram", result)]
            })

        elif action == "manualHist":

            hist_manual = np.zeros(256, dtype=int)

            for row in gray:
                for pixel in row:
                    hist_manual[pixel] += 1

            plt.figure(figsize=(8, 4))
            plt.plot(hist_manual)
            plt.title("Manual Counting Histogram")
            plt.xlabel("Pixel intensity")
            plt.ylabel("Number of pixels")

            result = plot_to_base64()

            return jsonify({
                "results": [make_plot("Manual Histogram", result)]
            })

        elif action == "calcHist":

            hist = cv2.calcHist(
                [gray], [0], None, [256], [0, 256]
            )

            plt.figure(figsize=(8, 4))
            plt.plot(hist)
            plt.xlim([0, 256])
            plt.title("calcHist (Gray)")
            plt.xlabel("Pixel intensity")
            plt.ylabel("Number of pixels")

            result = plot_to_base64()

            return jsonify({
                "results": [
                    make_plot("OpenCV Histogram", result)
                ]
            })

        elif action == "colorHist":

            plt.figure(figsize=(8, 4))

            for i, col in enumerate(("b", "g", "r")):
                h = cv2.calcHist(
                    [img], [i], None, [256], [0, 256]
                )
                plt.plot(h, color=col)

            plt.xlim([0, 256])
            plt.title("Color Histogram (BGR)")
            plt.xlabel("Pixel intensity")
            plt.ylabel("Number of pixels")

            result = plot_to_base64()

            return jsonify({
                "results": [make_plot("Color Histogram", result)]
            })

        elif action == "maskedHist":

            mask = np.zeros(gray.shape, np.uint8)
            mask[50:150, 50:150] = 255

            hist_masked = cv2.calcHist(
                [gray], [0], mask, [256], [0, 256]
            )

            plt.figure(figsize=(8, 4))
            plt.plot(hist_masked)
            plt.title("Masked Region Histogram")
            plt.xlabel("Pixel intensity")
            plt.ylabel("Number of pixels")

            result = plot_to_base64()

            return jsonify({
                "results": [
                    make_plot("Masked Histogram", result)
                ]
            })

        elif action == "hist16":

            hist16 = cv2.calcHist(
                [gray], [0], None, [16], [0, 256]
            )

            plt.figure(figsize=(8, 4))
            plt.plot(hist16)
            plt.title("16-Bin Histogram")
            plt.xlabel("Bin")
            plt.ylabel("Number of pixels")

            result = plot_to_base64()

            return jsonify({
                "results": [
                    make_plot("16-Bin Histogram", result),
                    {
                        "title": "Histogram Shape",
                        "text": str(hist16.shape)
                    }
                ]
            })

        elif action == "topHist":

            mask_top = np.zeros(gray.shape, np.uint8)
            mask_top[:gray.shape[0] // 2, :] = 255

            top_hist = cv2.calcHist(
                [gray], [0], mask_top, [256], [0, 256]
            )

            plt.figure(figsize=(8, 4))
            plt.plot(top_hist)
            plt.title("Top Half Histogram")
            plt.xlabel("Pixel intensity")
            plt.ylabel("Number of pixels")

            result = plot_to_base64()

            return jsonify({
                "results": [
                    make_plot("Top Half Histogram", result),
                    {
                        "title": "Top Half Pixels",
                        "text": str(int(top_hist.sum()))
                    }
                ]
            })

        elif action == "verifyHist":

            hist_all = cv2.calcHist(
                [gray], [0], None, [256], [0, 256]
            )

            total_pixels = gray.shape[0] * gray.shape[1]

            return jsonify({
                "results": [{
                    "title": "Pixel Count Verification",
                    "text": (
                        f"Histogram Sum: {int(hist_all.sum())} | "
                        f"H x W: {total_pixels} | "
                        f"Equal: {int(hist_all.sum()) == total_pixels}"
                    )
                }]
            })

        # ======================================
        # SECTION 06 - CMY COLOR MODEL
        # ======================================

        elif action == "cmy":

            bgr_normalized = img / 255.0

            B, G, R = cv2.split(bgr_normalized)

            C = 1.0 - R
            M = 1.0 - G
            Y = 1.0 - B

            cmy_image = cv2.merge([C, M, Y])

            cmy_uint8 = np.round(
                cmy_image * 255.0
            ).astype(np.uint8)

            return jsonify({
                "results": [
                    make_image("Original Image", img),
                    make_image("CMY Image", cmy_uint8)
                ]
            })

        # ======================================
        # SECTION 06 - CMYK COLOR MODEL
        # ======================================

        elif action in ["cmyk", "channels", "reconstruct"]:

            rgb_image = cv2.cvtColor(
                img, cv2.COLOR_BGR2RGB
            )

            rgb_normalized = rgb_image / 255.0

            r, g, b = cv2.split(rgb_normalized)

            k = 1.0 - np.maximum(
                np.maximum(r, g), b
            )

            eps = 1e-10

            c = (1.0 - r - k) / (1.0 - k + eps)
            m = (1.0 - g - k) / (1.0 - k + eps)
            y = (1.0 - b - k) / (1.0 - k + eps)

            cmyk_image = cv2.merge([c, m, y, k])

            cmyk_uint8 = np.round(
                cmyk_image * 255.0
            ).astype(np.uint8)

            if action == "cmyk":

                return jsonify({
                    "results": [
                        make_image("Original Image", img),
                        make_image("CMYK Image (4-Channel)", cmyk_uint8)
                    ]
                })

            elif action == "channels":

                channels = [
                    ("Cyan (C)", c),
                    ("Magenta (M)", m),
                    ("Yellow (Y)", y),
                    ("Black (K)", k)
                ]

                results = []

                for title, channel in channels:

                    plt.figure(figsize=(4, 4))
                    plt.imshow(channel, cmap="gray_r")
                    plt.title(title)
                    plt.axis("off")

                    results.append(
                        make_plot(title, plot_to_base64())
                    )

                return jsonify({"results": results})

            elif action == "reconstruct":

                reconstructed_rgb = (
                    255.0 *
                    (1.0 - cmyk_image[..., :3]) *
                    (1.0 - cmyk_image[..., 3:])
                )

                reconstructed_rgb = np.round(
                    reconstructed_rgb
                ).astype(np.uint8)

                reconstructed_bgr = cv2.cvtColor(
                    reconstructed_rgb, cv2.COLOR_RGB2BGR
                )

                return jsonify({
                    "results": [
                        make_image("Original Image", img),
                        make_image("Reconstructed RGB", reconstructed_bgr)
                    ]
                })

        # ======================================
        # SECTION 08 - DCT & IDCT
        # ======================================

        elif action in ["dctSpectrum", "dctCompress"]:

            h, w = gray.shape
            h, w = h - h % 8, w - w % 8

            if h < 8 or w < 8:
                return jsonify({"error": "Image dimensions must be at least 8x8."}), 400

            cropped = gray[:h, :w]
            shifted = np.float32(cropped) - 128.0

            dct_blocks = np.zeros_like(shifted)
            for i in range(0, h, 8):
                for j in range(0, w, 8):
                    dct_blocks[i:i+8, j:j+8] = cv2.dct(shifted[i:i+8, j:j+8])

            if action == "dctSpectrum":
                plt.figure(figsize=(5, 5))
                plt.imshow(np.log(np.abs(dct_blocks) + 1), cmap="gray")
                plt.title("8x8 DCT Spectrum (Log Scale)")
                plt.axis("off")

                return jsonify({
                    "results": [
                        make_image("Cropped Grayscale", cropped),
                        make_plot("DCT Spectrum (Log)", plot_to_base64())
                    ]
                })

            elif action == "dctCompress":
                try:
                    threshold = float(payload.get("threshold", 10))
                    if threshold < 0:
                        raise ValueError()
                except (ValueError, TypeError):
                    return jsonify({"error": "Invalid threshold value."}), 400

                zeros_before = int(np.sum(dct_blocks == 0))
                dct_thresh = dct_blocks.copy()
                dct_thresh[np.abs(dct_thresh) < threshold] = 0
                zeros_after = int(np.sum(dct_thresh == 0))

                rec = np.zeros_like(shifted)
                for i in range(0, h, 8):
                    for j in range(0, w, 8):
                        rec[i:i+8, j:j+8] = cv2.idct(dct_thresh[i:i+8, j:j+8])

                rec_uint8 = np.clip(rec + 128.0, 0, 255).astype(np.uint8)
                total_coeffs = dct_blocks.size
                zero_ratio = round((zeros_after / total_coeffs) * 100, 2)

                return jsonify({
                    "results": [
                        make_image("Original (Cropped)", cropped),
                        make_image(f"After IDCT (T = {threshold})", rec_uint8),
                        {
                            "title": "Compression Statistics",
                            "text": (
                                f"Zeros Before: {zeros_before} | "
                                f"Zeros After: {zeros_after} ({zero_ratio}% zeros)"
                            )
                        }
                    ]
                })

        # ======================================
        # SECTION 09 - WAVELET TRANSFORM (2D DWT)
        # ======================================

        elif action in ["dwtSingle", "dwtSingleRec", "dwtMulti", "dwtMultiRec"]:

            wavelet = payload.get("wavelet", "db5")
            if wavelet not in pywt.wavelist(kind="discrete"):
                return jsonify({"error": "Unsupported wavelet type."}), 400

            if action in ["dwtSingle", "dwtSingleRec"]:
                coeffs = pywt.dwt2(gray, wavelet)
                cA, (cH, cV, cD) = coeffs

                if action == "dwtSingle":
                    bands = [
                        (f"cA Approximation ({wavelet})", cA),
                        (f"cH Horizontal ({wavelet})", cH),
                        (f"cV Vertical ({wavelet})", cV),
                        (f"cD Diagonal ({wavelet})", cD),
                    ]
                    results = []
                    for title, band in bands:
                        plt.figure(figsize=(4, 4))
                        plt.imshow(band, cmap="gray")
                        plt.title(title)
                        plt.axis("off")
                        results.append(make_plot(title, plot_to_base64()))

                    return jsonify({"results": results})

                elif action == "dwtSingleRec":
                    rec = pywt.idwt2(coeffs, wavelet)
                    rec_uint8 = np.clip(rec, 0, 255).astype(np.uint8)

                    return jsonify({
                        "results": [
                            make_image("Original Grayscale", gray),
                            make_image(f"Reconstructed IDWT ({wavelet})", rec_uint8)
                        ]
                    })

            elif action in ["dwtMulti", "dwtMultiRec"]:
                try:
                    level = int(payload.get("level", 3))
                    max_lvl = pywt.dwt_max_level(min(gray.shape), pywt.Wavelet(wavelet).dec_len)
                    if level < 1 or level > max(1, max_lvl):
                        return jsonify({"error": f"Level must be between 1 and {max(1, max_lvl)} for this image."}), 400
                except (ValueError, TypeError):
                    return jsonify({"error": "Invalid decomposition level."}), 400

                coeffs_multi = pywt.wavedec2(gray, wavelet, level=level)
                cA_n = coeffs_multi[0]
                (cH_n, cV_n, cD_n) = coeffs_multi[1]

                if action == "dwtMulti":
                    bands = [
                        (f"Level {level} · cA (Approximation)", cA_n),
                        (f"Level {level} · cH (Horizontal)", cH_n),
                        (f"Level {level} · cV (Vertical)", cV_n),
                        (f"Level {level} · cD (Diagonal)", cD_n),
                    ]
                    results = []
                    for title, band in bands:
                        plt.figure(figsize=(4, 4))
                        plt.imshow(band, cmap="gray")
                        plt.title(title)
                        plt.axis("off")
                        results.append(make_plot(title, plot_to_base64()))

                    return jsonify({"results": results})

                elif action == "dwtMultiRec":
                    rec_multi = pywt.waverec2(coeffs_multi, wavelet)
                    rec_uint8 = np.clip(rec_multi, 0, 255).astype(np.uint8)

                    return jsonify({
                        "results": [
                            make_image("Original Grayscale", gray),
                            make_image(f"Reconstructed ({level} Levels, {wavelet})", rec_uint8)
                        ]
                    })

        return jsonify({"error": "Unknown processing operation."}), 400

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ==========================================
# SINGLE PIXEL RGB TO CMYK CONVERTER
# ==========================================

@app.route("/api/convert", methods=["POST"])
def convert_pixel():

    data = request.json

    try:
        r = int(data["r"])
        g = int(data["g"])
        b = int(data["b"])

        if any(v < 0 or v > 255 for v in [r, g, b]):
            raise ValueError()

    except (ValueError, TypeError, KeyError):
        return jsonify({"error": "Invalid RGB values."}), 400

    rn, gn, bn = r / 255.0, g / 255.0, b / 255.0

    k_val = 1.0 - max(rn, gn, bn)

    denominator = 1.0 - k_val + 1e-10

    c_val = (1.0 - rn - k_val) / denominator
    m_val = (1.0 - gn - k_val) / denominator
    y_val = (1.0 - bn - k_val) / denominator

    return jsonify({
        "c": round(c_val, 2),
        "m": round(m_val, 2),
        "y": round(y_val, 2),
        "k": round(k_val, 2)
    })


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":
    app.run(debug=True, port=5000)