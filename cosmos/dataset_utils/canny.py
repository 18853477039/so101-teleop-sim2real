import argparse
import os
import subprocess

import cv2
import numpy as np
import warp as wp


@wp.kernel
def rgb_to_grey_and_blur(data_in: wp.array3d(dtype=wp.uint8), data_out: wp.array2d(dtype=wp.uint8)):
    i, j = wp.tid()
    height = data_in.shape[0]
    width = data_in.shape[1]

    if i > 0 and i < height - 1 and j > 0 and j < width - 1:
        kernel = wp.mat33f(1.0, 2.0, 1.0, 2.0, 4.0, 2.0, 1.0, 2.0, 1.0) / 16.0
        sum = 0.0
        for ki in range(-1, 2):
            for kj in range(-1, 2):
                gray_val = (
                    wp.float(data_in[i + ki, j + kj, 0]) * 0.299
                    + wp.float(data_in[i + ki, j + kj, 1]) * 0.587
                    + wp.float(data_in[i + ki, j + kj, 2]) * 0.114
                )
                sum += gray_val * kernel[ki + 1, kj + 1]
        data_out[i, j] = wp.uint8(wp.clamp(sum, 0.0, 255.0))
    else:
        data_out[i, j] = wp.uint8(
            wp.float(data_in[i, j, 0]) * 0.299 + wp.float(data_in[i, j, 1]) * 0.587 + wp.float(data_in[i, j, 2]) * 0.114
        )


@wp.kernel
def sobel_and_suppress(
    data_in: wp.array2d(dtype=wp.uint8),
    data_out: wp.array3d(dtype=wp.uint8),
    low_threshold: float,
    high_threshold: float,
):
    i, j = wp.tid()
    height = data_in.shape[0]
    width = data_in.shape[1]

    if i > 0 and i < height - 2 and j > 0 and j < width - 2:
        gx = (
            -1.0 * wp.float(data_in[i - 1, j - 1])
            + -2.0 * wp.float(data_in[i, j - 1])
            + -1.0 * wp.float(data_in[i + 1, j - 1])
            + 1.0 * wp.float(data_in[i - 1, j + 1])
            + 2.0 * wp.float(data_in[i, j + 1])
            + 1.0 * wp.float(data_in[i + 1, j + 1])
        )
        gy = (
            -1.0 * wp.float(data_in[i - 1, j - 1])
            + -2.0 * wp.float(data_in[i - 1, j])
            + -1.0 * wp.float(data_in[i - 1, j + 1])
            + 1.0 * wp.float(data_in[i + 1, j - 1])
            + 2.0 * wp.float(data_in[i + 1, j])
            + 1.0 * wp.float(data_in[i + 1, j + 1])
        )
        magnitude = wp.sqrt(gx * gx + gy * gy)
        angle = wp.atan2(gy, gx) * 180.0 / 3.14159
        if angle < 0:
            angle += 180.0
        g00 = wp.float(0.0)
        g01 = wp.float(0.0)
        xstep = wp.float(0.0)
        ystep = wp.float(0.0)
        if angle <= 22.5 or angle > 157.5:
            xstep = wp.float(1.0)
            ystep = wp.float(0.0)
        elif angle > 22.5 and angle <= 67.5:
            xstep = wp.float(1.0)
            ystep = wp.float(1.0)
        elif angle > 67.5 and angle <= 112.5:
            xstep = wp.float(0.0)
            ystep = wp.float(1.0)
        else:
            xstep = wp.float(-1.0)
            ystep = wp.float(1.0)
        x1 = wp.float(j) + xstep
        y1 = wp.float(i) + ystep
        if x1 >= 0 and x1 < width and y1 >= 0 and y1 < height:
            x1_floor = wp.int32(x1)
            y1_floor = wp.int32(y1)
            if x1_floor >= 0 and x1_floor < width - 1 and y1_floor >= 0 and y1_floor < height - 1:
                gx1 = (
                    -1.0 * wp.float(data_in[y1_floor - 1, x1_floor - 1])
                    + -2.0 * wp.float(data_in[y1_floor, x1_floor - 1])
                    + -1.0 * wp.float(data_in[y1_floor + 1, x1_floor - 1])
                    + 1.0 * wp.float(data_in[y1_floor - 1, x1_floor + 1])
                    + 2.0 * wp.float(data_in[y1_floor, x1_floor + 1])
                    + 1.0 * wp.float(data_in[y1_floor + 1, x1_floor + 1])
                )
                gy1 = (
                    -1.0 * wp.float(data_in[y1_floor - 1, x1_floor - 1])
                    + -2.0 * wp.float(data_in[y1_floor - 1, x1_floor])
                    + -1.0 * wp.float(data_in[y1_floor - 1, x1_floor + 1])
                    + 1.0 * wp.float(data_in[y1_floor + 1, x1_floor - 1])
                    + 2.0 * wp.float(data_in[y1_floor + 1, x1_floor])
                    + 1.0 * wp.float(data_in[y1_floor + 1, x1_floor + 1])
                )
                g00 = wp.sqrt(gx1 * gx1 + gy1 * gy1)
        x2 = wp.float(j) - xstep
        y2 = wp.float(i) - ystep
        if x2 >= 0 and x2 < width and y2 >= 0 and y2 < height:
            x2_floor = wp.int32(x2)
            y2_floor = wp.int32(y2)
            if x2_floor >= 0 and x2_floor < width - 1 and y2_floor >= 0 and y2_floor < height - 1:
                gx2 = (
                    -1.0 * wp.float(data_in[y2_floor - 1, x2_floor - 1])
                    + -2.0 * wp.float(data_in[y2_floor, x2_floor - 1])
                    + -1.0 * wp.float(data_in[y2_floor + 1, x2_floor - 1])
                    + 1.0 * wp.float(data_in[y2_floor - 1, x2_floor + 1])
                    + 2.0 * wp.float(data_in[y2_floor, x2_floor + 1])
                    + 1.0 * wp.float(data_in[y2_floor + 1, x2_floor + 1])
                )
                gy2 = (
                    -1.0 * wp.float(data_in[y2_floor - 1, x2_floor - 1])
                    + -2.0 * wp.float(data_in[y2_floor - 1, x2_floor])
                    + -1.0 * wp.float(data_in[y2_floor - 1, x2_floor + 1])
                    + 1.0 * wp.float(data_in[y2_floor + 1, x2_floor - 1])
                    + 2.0 * wp.float(data_in[y2_floor + 1, x2_floor])
                    + 1.0 * wp.float(data_in[y2_floor + 1, x2_floor + 1])
                )
                g01 = wp.sqrt(gx2 * gx2 + gy2 * gy2)
        if magnitude > g00 and magnitude > g01:
            scaled_magnitude = magnitude * 3.0
            if scaled_magnitude >= high_threshold:
                data_out[i, j, 0] = wp.uint8(255)
            elif scaled_magnitude >= low_threshold:
                data_out[i, j, 0] = wp.uint8(127)
            else:
                data_out[i, j, 0] = wp.uint8(0)
        else:
            data_out[i, j, 0] = wp.uint8(0)
    else:
        data_out[i, j, 0] = wp.uint8(0)


@wp.kernel
def hysteresis_thresholding(data_inout: wp.array3d(dtype=wp.uint8)):
    i, j = wp.tid()
    height = data_inout.shape[0]
    width = data_inout.shape[1]

    if i > 0 and i < height - 1 and j > 0 and j < width - 1:
        if data_inout[i, j, 0] == 127:
            has_strong_neighbor = float(0.0)
            for di in range(-1, 2):
                if i + di < 0 or i + di >= height:
                    continue
                for dj in range(-1, 2):
                    if j + dj < 0 or j + dj >= width:
                        continue
                    if di == 0 and dj == 0:
                        continue
                    if data_inout[i + di, j + dj, 0] == 255:
                        has_strong_neighbor += 1.0
                        break
                if has_strong_neighbor >= 1.0:
                    break
            if has_strong_neighbor >= 1.0:
                data_inout[i, j, 0] = wp.uint8(255)
            else:
                data_inout[i, j, 0] = wp.uint8(0)
    data_inout[i, j, 1] = data_inout[i, j, 0]
    data_inout[i, j, 2] = data_inout[i, j, 0]


class Canny:
    def __init__(
        self,
        canny_threshold_low: int = 10,
        canny_threshold_high: int = 100,
    ):
        self._canny_threshold_low = canny_threshold_low
        self._canny_threshold_high = canny_threshold_high
        self._cached_buffers = {}
           

    def _get_canny_edges(self, rgb_image):
        """Get Canny edges from an RGB image.

        Args:
            rgb_image: RGB image array (H,W,3) - numpy or Warp array
        """
        if hasattr(rgb_image, "numpy"):
            rgb_np = rgb_image.numpy()
        else:
            rgb_np = np.asarray(rgb_image)
        if not isinstance(rgb_np, np.ndarray):
            raise TypeError(f"_get_canny_edges expects array-like input, got {type(rgb_image)}")
        if rgb_np.dtype != np.uint8:
            max_val = float(np.max(rgb_np))
            rgb_np = (np.clip(rgb_np, 0, 1) * 255).astype(np.uint8) if max_val <= 1 else rgb_np.astype(np.uint8)
        height, width = rgb_np.shape[:2]
        rgb_3ch = rgb_np[:, :, :3].copy()
        device = "cuda"
        rgb_wp = wp.from_numpy(rgb_3ch, dtype=wp.uint8, device=device)

        if self._cached_buffers.get("greyscale") is None or self._cached_buffers["greyscale"].shape != (height, width):
            self._cached_buffers["greyscale"] = wp.empty(
                dtype=wp.uint8,
                shape=(height, width),
                device=device,
            )
        canny_edges_out = wp.empty(dtype=wp.uint8, shape=(height, width, 3), device=device)

        wp.launch(
            kernel=rgb_to_grey_and_blur,
            dim=(height, width),
            inputs=[rgb_wp, self._cached_buffers["greyscale"]],
            device=device,
        )
        wp.launch(
            kernel=sobel_and_suppress,
            dim=(height, width),
            inputs=[
                self._cached_buffers["greyscale"],
                canny_edges_out,
                float(self._canny_threshold_low),
                float(self._canny_threshold_high),
            ],
            device=device,
        )
        wp.launch(
            kernel=hysteresis_thresholding,
            dim=(height, width),
            inputs=[canny_edges_out],
            device=device,
        )
        return canny_edges_out

    def _combine_canny_maps(self, canny1, canny2):
        """Combine two Canny edge maps by taking the max pixel value at each location.

        Args:
            canny1: First edge map (H,W,3) - Warp or numpy array
            canny2: Second edge map (H,W,3) - Warp or numpy array

        Returns:
            Combined edge map (H,W,3) as uint8 numpy array
        """
        c1 = canny1.numpy() if hasattr(canny1, "numpy") else np.asarray(canny1)
        c2 = canny2.numpy() if hasattr(canny2, "numpy") else np.asarray(canny2)
        return np.maximum(c1, c2).astype(np.uint8)

    def process_video(
        self,
        color_path: str,
        segmentation_path: str,
        output_path: str | None = None,
    ) -> str:
        """Apply Canny edge detection to a color and a segmentation video, combine, and save.

        Runs Canny independently on each source and merges them with a
        pixel-wise max (same logic as GenAIWriter._combine_canny_maps).

        Args:
            color_path: Path to the color / RGB .mp4 video.
            segmentation_path: Path to the segmentation .mp4 video.
            output_path: Path for the output video. If None, derives from
                         color_path by appending a '_canny' suffix.

        Returns:
            The path to the saved output video.
        """
        for p, label in [(color_path, "color"), (segmentation_path, "segmentation")]:
            if not os.path.isfile(p):
                raise FileNotFoundError(f"{label} video not found: {p}")

        if output_path is None:
            base, ext = os.path.splitext(color_path)
            # Expect filenames like *_###.mp4 — insert "canny" before the numeric suffix
            prefix, sep, suffix = base.rpartition("_")
            if sep and suffix.isdigit():
                output_path = f"{prefix}_canny_{suffix}{ext}"
            else:
                output_path = f"{base}_canny{ext}"

        cap_color = cv2.VideoCapture(color_path)
        cap_seg = cv2.VideoCapture(segmentation_path)
        if not cap_color.isOpened():
            raise RuntimeError(f"Could not open color video: {color_path}")
        if not cap_seg.isOpened():
            raise RuntimeError(f"Could not open segmentation video: {segmentation_path}")

        fps = cap_color.get(cv2.CAP_PROP_FPS)
        width = int(cap_color.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap_color.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap_color.get(cv2.CAP_PROP_FRAME_COUNT))

        # Use ffmpeg to write the output video (h264 in mp4 container)
        ffmpeg_cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}",
            "-r", str(fps),
            "-i", "-",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "18",
            output_path,
        ]
        ffmpeg_proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

        wp.init()
        frame_idx = 0
        try:
            while True:
                ret_c, frame_color_bgr = cap_color.read()
                ret_s, frame_seg_bgr = cap_seg.read()
                if not ret_c or not ret_s:
                    break
                # OpenCV loads BGR; convert to RGB for the Canny pipeline
                color_rgb = cv2.cvtColor(frame_color_bgr, cv2.COLOR_BGR2RGB)
                seg_rgb = cv2.cvtColor(frame_seg_bgr, cv2.COLOR_BGR2RGB)

                canny_color = self._get_canny_edges(color_rgb)
                canny_seg = self._get_canny_edges(seg_rgb)
                combined = self._combine_canny_maps(canny_color, canny_seg)
                # combined = canny_seg.numpy()

                ffmpeg_proc.stdin.write(combined.tobytes())
                frame_idx += 1
                if frame_idx % 50 == 0 or frame_idx == total_frames:
                    print(f"  Processed {frame_idx}/{total_frames} frames")
        finally:
            cap_color.release()
            cap_seg.release()
            ffmpeg_proc.stdin.close()
            ffmpeg_proc.wait()
            if ffmpeg_proc.returncode != 0:
                stderr = ffmpeg_proc.stderr.read().decode()
                raise RuntimeError(f"ffmpeg exited with code {ffmpeg_proc.returncode}:\n{stderr}")

        print(f"Saved combined canny video to: {output_path}")
        return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Apply GPU-accelerated Canny edge detection to color + segmentation videos and combine."
    )
    parser.add_argument("--color", type=str, required=True, help="Path to the color / RGB .mp4 video.")
    parser.add_argument("--segmentation", type=str, required=True, help="Path to the segmentation .mp4 video.")
    parser.add_argument(
        "--low", type=int, default=5, help="Canny low threshold (default: 10)"
    )
    parser.add_argument(
        "--high", type=int, default=70, help="Canny high threshold (default: 100)"
    )
    args = parser.parse_args()

    canny = Canny(canny_threshold_low=args.low, canny_threshold_high=args.high)
    canny.process_video(args.color, args.segmentation)


if __name__ == "__main__":
    main()
