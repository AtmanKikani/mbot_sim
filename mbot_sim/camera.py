"""Camera: GPU render + lens distortion + motion blur + latency + sensor noise."""
import mujoco
import numpy as np


def intrinsics(c):
    f = c["width"] / 2 / np.tan(np.radians(c["hfov_deg"] / 2))
    return np.array([[f, 0, (c["width"] - 1) / 2], [0, f, (c["height"] - 1) / 2], [0, 0, 1.0]]), np.array(c["k"], float)


class Camera:
    MARGIN = 1.12              # render a little wider than needed, so distortion has pixels to pull in

    def __init__(self, model, c, nominal, rng, look=1.0):
        import cv2
        self.cv2, self.c, self.rng, self.m = cv2, c, rng, model
        self.K, self.D = intrinsics(nominal)                        # what /camera/camera_info claims
        Kt, Dt = intrinsics(c); w, h = c["width"], c["height"]      # what the lens really does
        W, H = int(w * self.MARGIN) // 2 * 2, int(h * self.MARGIN) // 2 * 2
        model.cam_fovy[model.camera("cam").id] = np.degrees(2 * np.arctan(H / 2 / Kt[1, 1]))
        Kr = np.array([[Kt[0, 0], 0, (W - 1) / 2], [0, Kt[1, 1], (H - 1) / 2], [0, 0, 1]])
        uv = np.stack(np.meshgrid(np.arange(w), np.arange(h)), -1).reshape(-1, 1, 2).astype(np.float64)
        n = cv2.undistortPoints(uv, Kt, Dt).reshape(h, w, 2)
        self.map = (n[..., 0] * Kr[0, 0] + Kr[0, 2]).astype(np.float32), (n[..., 1] * Kr[1, 1] + Kr[1, 2]).astype(np.float32)
        self.r = mujoco.Renderer(model, H, W); self.opt = mujoco.MjvOption(); self.opt.geomgroup[:] = 1
        z = min(look, 1.0); self.gain = 1 + z * rng.uniform(-.2, .25); self.wb = 1 + z * rng.uniform(-.06, .06, 3); self.gamma = 1 + z * rng.uniform(-.15, .15)
        self.acc, self.n = None, 0
        Y, X = np.mgrid[0:h, 0:w]; self.vig = (1 - .25 * (((X - w / 2) ** 2 + (Y - h / 2) ** 2) / (w * w / 4 + h * h / 4)))[..., None].astype(np.float32)

    def expose(self, d):
        self.r.update_scene(d, "cam", self.opt); a = self.r.render().astype(np.float32)
        self.acc = a if self.acc is None else self.acc + a; self.n += 1

    def read(self):
        """Finish the frame: uint8 RGB."""
        a = self.cv2.remap(self.acc / self.n, *self.map, self.cv2.INTER_LINEAR, borderMode=self.cv2.BORDER_REPLICATE); self.acc, self.n = None, 0
        a = 255 * np.power(np.clip(a * self.vig * self.gain * self.wb / 255, 0, 1), self.gamma)
        a += self.rng.standard_normal((*a.shape[:2], 1), np.float32) * self.c["noise"] + self.rng.standard_normal(a.shape, np.float32) * self.c["noise"] * .5
        return np.clip(a, 0, 255).astype(np.uint8)

    def view(self, d, cam, size=None):
        """Free view for pictures and videos (no noise)."""
        self.r.update_scene(d, cam, self.opt); return self.r.render().copy()

    def close(self): self.r.close()
