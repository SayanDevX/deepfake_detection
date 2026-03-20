import os
import sys

# PyInstaller --windowed mode sets sys.stdout/stderr to None.
# If any library tries to print warnings (like ONNX falling back to CPU), it crashes.
class DummyIO:
    def write(self, *args, **kwargs): pass
    def flush(self, *args, **kwargs): pass
if getattr(sys, 'frozen', False) and sys.stdout is None:
    sys.stdout = DummyIO()
    sys.stderr = DummyIO()

import av
import cv2
import time
import queue
import threading
import numpy as np
import torch
import torch.nn as nn
import timm
from PIL import Image
from torchvision import transforms
from huggingface_hub import hf_hub_download
from concurrent.futures import ThreadPoolExecutor

import customtkinter as ctk
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from detector import detect_faces, init_detector
from aligner import PADDING_RATIO

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

# Default Global Settings
DETECT_WORKERS = 8
CLASSIFY_BATCH = 16
FAKE_THRESHOLD = 0.5
SAVE_PER = 3

class XceptionDetector(nn.Module):
    def __init__(self):
        super().__init__()
        base = timm.create_model("xception", pretrained=False, num_classes=0)
        self.backbone = base
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(base.num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 2),
        )

    def forward(self, x):
        return self.classifier(self.backbone(x))


class DeepFakeApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("DeepFake Detector PRO")
        self.geometry("1100x750")
        self.minsize(1000, 650)

        # State vars
        self.video_path = None
        self.is_running = False
        self.df_model = None
        self.df_transform = None
        
        # User settings
        self.use_gpu = torch.cuda.is_available()
        self.detect_height = 480
        self.output_size = 1024

        self._build_ui()
        self._build_splash()
        self.after(500, self._load_models_async)

    def _build_splash(self):
        self.splash = ctk.CTkToplevel(self)
        self.splash.title("Loading Detector")
        self.splash.geometry("400x200")
        self.splash.attributes("-topmost", True)
        self.splash.overrideredirect(True) # borderless
        
        # Center the splash screen
        x = self.winfo_x() + (self.winfo_width()  // 2) - 200
        y = self.winfo_y() + (self.winfo_height() // 2) - 100
        self.splash.geometry(f"+{max(0, x)}+{max(0, y)}")

        frame = ctk.CTkFrame(self.splash, corner_radius=10, border_width=2, border_color="#2b7bfa")
        frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        lbl_load = ctk.CTkLabel(frame, text="DeepFake Detector PRO", font=ctk.CTkFont(size=20, weight="bold"))
        lbl_load.pack(pady=(30, 10))
        
        self.lbl_splash_state = ctk.CTkLabel(frame, text="Initializing AI Models...", text_color="#f39c12")
        self.lbl_splash_state.pack(pady=(0, 20))
        
        self.splash_prog = ctk.CTkProgressBar(frame, mode="indeterminate", width=300)
        self.splash_prog.pack()
        self.splash_prog.start()
        
        # Disable main window interactions
        self.attributes("-disabled", True)

    def _build_ui(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # ----- SIDEBAR -----
        self.sidebar = ctk.CTkFrame(self, width=280, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nswe")
        self.sidebar.grid_rowconfigure(8, weight=1)

        self.logo_label = ctk.CTkLabel(
            self.sidebar, text="DeepFake Detector", font=ctk.CTkFont(size=20, weight="bold")
        )
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 10))

        # File selection
        self.btn_select = ctk.CTkButton(
            self.sidebar, text="Select Video", command=self._select_video, fg_color="#2b7bfa"
        )
        self.btn_select.grid(row=1, column=0, padx=20, pady=10)

        self.lbl_vid_info = ctk.CTkLabel(
            self.sidebar, text="No video selected.", text_color="gray", justify="left", wraplength=240
        )
        self.lbl_vid_info.grid(row=2, column=0, padx=20, pady=5)
        
        # ---------------- SETTINGS ----------------
        self.lbl_opts = ctk.CTkLabel(self.sidebar, text="Settings", font=ctk.CTkFont(size=14, weight="bold"))
        self.lbl_opts.grid(row=3, column=0, padx=20, pady=(15, 5), sticky="w")
        
        # Hardware Toggle
        self.hw_var = ctk.StringVar(value="GPU (CUDA)" if self.use_gpu else "CPU")
        self.opt_hw = ctk.CTkOptionMenu(
            self.sidebar, values=["GPU (CUDA)", "CPU"], variable=self.hw_var, command=self._change_hw
        )
        self.opt_hw.grid(row=4, column=0, padx=20, pady=5, sticky="ew")
        if not torch.cuda.is_available():
            self.opt_hw.configure(state="disabled") # lock to CPU if no NVIDIA GPU
        
        # Detect Height Slider
        self.lbl_det_h = ctk.CTkLabel(self.sidebar, text=f"Detect Height: {self.detect_height}p")
        self.lbl_det_h.grid(row=5, column=0, padx=20, pady=(10, 0), sticky="w")
        self.sld_det_h = ctk.CTkSlider(self.sidebar, from_=120, to=960, number_of_steps=7, command=self._sl_det_h)
        self.sld_det_h.set(self.detect_height)
        self.sld_det_h.grid(row=6, column=0, padx=20, pady=5, sticky="ew")
        
        # Output Crop Size Slider
        self.lbl_out_s = ctk.CTkLabel(self.sidebar, text=f"Crop Size: {self.output_size}px")
        self.lbl_out_s.grid(row=7, column=0, padx=20, pady=(0, 0), sticky="w")
        self.sld_out_s = ctk.CTkSlider(self.sidebar, from_=256, to=1024, number_of_steps=6, command=self._sl_out_s)
        self.sld_out_s.set(self.output_size)
        self.sld_out_s.grid(row=8, column=0, padx=20, pady=5, sticky="ew")
        
        # ------------------------------------------

        self.btn_run = ctk.CTkButton(
            self.sidebar, text="Run Detection", command=self._start_detection, state="disabled", fg_color="#107c41"
        )
        self.btn_run.grid(row=9, column=0, padx=20, pady=20)

        self.lbl_status = ctk.CTkLabel(self.sidebar, text="Loading AI models...", text_color="#f39c12")
        self.lbl_status.grid(row=10, column=0, padx=20, pady=5)

        self.progressbar = ctk.CTkProgressBar(self.sidebar)
        self.progressbar.grid(row=11, column=0, padx=20, pady=(5, 20))
        self.progressbar.set(0)

        # ----- MAIN CONTENT -----
        self.main_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.main_frame.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")
        self.main_frame.grid_columnconfigure(0, weight=1)
        self.main_frame.grid_rowconfigure(1, weight=1)

        # Verdict Banner
        self.lbl_verdict = ctk.CTkLabel(
            self.main_frame,
            text="READY",
            font=ctk.CTkFont(size=28, weight="bold"),
            fg_color="#333333",
            corner_radius=10,
            pady=15,
        )
        self.lbl_verdict.grid(row=0, column=0, sticky="ew", pady=(0, 20))

        # Chart and Log Split
        self.split_frame = ctk.CTkFrame(self.main_frame, fg_color="transparent")
        self.split_frame.grid(row=1, column=0, sticky="nsew")
        self.split_frame.grid_columnconfigure(0, weight=2)
        self.split_frame.grid_columnconfigure(1, weight=1)
        self.split_frame.grid_rowconfigure(0, weight=1)

        # Matplotlib Figure
        self.fig = Figure(figsize=(5, 4), dpi=100, facecolor="#2b2b2b")
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor("#2b2b2b")
        self.ax.tick_params(colors="white")
        for spine in self.ax.spines.values():
            spine.set_color("#555555")
        self.ax.set_title("Probability Timeline", color="white")
        self.ax.set_ylim(-5, 105)
        self.ax.set_ylabel("FAKE Probability (%)", color="white")
        self.ax.set_xlabel("Frame", color="white")

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.split_frame)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        # Log Textbox
        self.log_box = ctk.CTkTextbox(self.split_frame, font=ctk.CTkFont(family="Consolas", size=12))
        self.log_box.grid(row=0, column=1, sticky="nsew")
        self.log_box.insert("0.0", "Logs will appear here...\n")

    def _log(self, text):
        self.log_box.insert("end", text + "\n")
        self.log_box.see("end")
        
    def _sl_det_h(self, val):
        self.detect_height = int(val)
        self.lbl_det_h.configure(text=f"Detect Height: {self.detect_height}p")
        
    def _sl_out_s(self, val):
        self.output_size = int(val)
        self.lbl_out_s.configure(text=f"Crop Size: {self.output_size}px")
        
    def _change_hw(self, val):
        self.use_gpu = ("GPU" in val)
        self._log(f"[Settings] Hardware set to {'GPU (CUDA)' if self.use_gpu else 'CPU'}")
        # Trigger reload of PyTorch model on the new device
        self.lbl_status.configure(text="Switching device...", text_color="#f39c12")
        self.btn_run.configure(state="disabled")
        threading.Thread(target=self._load_models_thread, daemon=True).start()

    def _load_models_async(self):
        threading.Thread(target=self._load_models_thread, daemon=True).start()

    def _load_models_thread(self):
        try:
            device = torch.device("cuda" if self.use_gpu and torch.cuda.is_available() else "cpu")
            self._log(f"[System] Initializing model on {str(device).upper()}...")
            
            # Unload old model to clear VRAM if switching
            if self.df_model is not None:
                self.df_model.cpu()
                torch.cuda.empty_cache()

            model = XceptionDetector()
            ckpt_path = hf_hub_download(
                repo_id="huzaifanasirrr/faceforge-detector", filename="detector_best.pth"
            )
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            state = ckpt.get("model_state_dict", ckpt)
            remapped = {
                "backbone." + k[len("xception.") :] if k.startswith("xception.") else k: v
                for k, v in state.items()
            }
            model.load_state_dict(remapped, strict=False)
            model.eval().to(device)
            if device.type == "cuda":
                model = model.half()

            self.df_model = model
            self.df_transform = transforms.Compose([
                transforms.Resize((299, 299)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ])
            
            self.after(0, lambda: self._log("[System] Configured hardware acceleration safely."))
            self._log("[System] XceptionNet loaded successfully.")
            self.after(0, self._on_models_loaded)
        except Exception as e:
            self.after(0, lambda: self._log(f"[ERROR] Failed to load models: {str(e)}"))
            self.after(0, lambda: self.lbl_status.configure(text="Model Load Failed", text_color="red"))
            if hasattr(self, 'lbl_splash_state'):
                self.after(0, lambda: self.lbl_splash_state.configure(text="Failed to load models.", text_color="red"))

    def _on_models_loaded(self):
        if hasattr(self, 'splash'):
            self.attributes("-disabled", False)
            self.splash.destroy()
            del self.splash
            
        self.lbl_status.configure(text="App Ready", text_color="#2ecc71")
        if self.video_path:
            self.btn_run.configure(state="normal")
            
        # Unlock controls
        self.sld_det_h.configure(state="normal")
        self.sld_out_s.configure(state="normal")
        self.opt_hw.configure(state="normal")
        self.btn_select.configure(state="normal")

    def _select_video(self):
        if self.is_running: return
        path = ctk.filedialog.askopenfilename(
            title="Select Video", filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv")]
        )
        if path:
            self.video_path = path
            name = os.path.basename(path)
            self.lbl_vid_info.configure(text=f"File: {name}")
            self._log(f"\n[System] Selected video: {name}")
            if self.df_model is not None:
                self.btn_run.configure(state="normal")
            
            # Reset UI
            self.ax.clear()
            self.ax.set_facecolor("#2b2b2b")
            self.ax.set_title("Probability Timeline", color="white")
            self.ax.set_ylim(-5, 105)
            self.ax.set_ylabel("FAKE Probability (%)", color="white")
            self.ax.set_xlabel("Frame", color="white")
            self.canvas.draw()
            self.lbl_verdict.configure(text="READY", fg_color="#333333", text_color="white")
            self.progressbar.set(0)

    def _start_detection(self):
        if self.is_running or not self.video_path: return
        
        self.is_running = True
        self.btn_select.configure(state="disabled")
        self.btn_run.configure(state="disabled")
        # Lock settings during run
        self.sld_det_h.configure(state="disabled")
        self.sld_out_s.configure(state="disabled")
        self.opt_hw.configure(state="disabled")
        
        self.lbl_status.configure(text="Running Analysis...", text_color="#f39c12")
        self.lbl_verdict.configure(text="ANALYZING...", fg_color="#e67e22")
        self.log_box.delete("1.0", "end")
        self._log(f"[Pipeline] Starting analysis on {os.path.basename(self.video_path)}")
        self._log(f"[Pipeline] Settings: HW={self.hw_var.get()} | DetHeight={self.detect_height}p | Crop={self.output_size}px")
        self.progressbar.set(0)

        # Clear chart
        self.ax.clear()
        self.ax.set_facecolor("#2b2b2b")
        self.ax.set_ylim(-5, 105)
        self.ax.set_title("Probability Timeline", color="white")
        self.ax.set_ylabel("FAKE Probability (%)", color="white")
        self.ax.set_xlabel("Frame", color="white")
        self.canvas.draw()

        self.results_data = {"frames": [], "fake_probs": []}
        threading.Thread(target=self._pipeline_thread, daemon=True).start()

    @torch.inference_mode()
    def _classify_batch(self, crop_list_bgr):
        device = next(self.df_model.parameters()).device
        imgs = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crop_list_bgr]
        t = torch.stack([self.df_transform(i) for i in imgs]).to(device)
        if device.type == "cuda": t = t.half()
        probs = torch.softmax(self.df_model(t), dim=1).cpu().float()
        return [(float(p[0]), float(p[1])) for p in probs]

    def _update_chart(self, frame_id, fake_prob):
        self.results_data["frames"].append(frame_id)
        self.results_data["fake_probs"].append(fake_prob * 100)
        
        self.ax.clear()
        self.ax.set_facecolor("#2b2b2b")
        self.ax.set_ylim(-5, 105)
        self.ax.set_title("Probability Timeline", color="white")
        self.ax.set_ylabel("FAKE Probability (%)", color="white")
        self.ax.set_xlabel("Frame", color="white")
        
        frames = self.results_data["frames"]
        probs = self.results_data["fake_probs"]
        
        self.ax.plot(frames, probs, color="#e74c3c", linewidth=2)
        self.ax.fill_between(frames, probs, 0, color="#e74c3c", alpha=0.3)
        self.ax.axhline(50, color="gray", linestyle="--", alpha=0.5)
        
        self.canvas.draw_idle()

    def _pipeline_thread(self):
        try:
            # Re-init ONNX detector with user's settings
            det_size = (int(self.detect_height*1.5), self.detect_height) # rough 16:9 box
            init_detector(use_gpu=self.use_gpu, det_size=det_size)
            
            pav = av.open(self.video_path)
            pvs = pav.streams.video[0]
            raw_w, raw_h = pvs.width, pvs.height
            total_video_frames = pvs.frames if pvs.frames > 0 else 1000
            pav.close()

            probe = cv2.VideoCapture(self.video_path)
            rotate_deg = int(probe.get(cv2.CAP_PROP_ORIENTATION_META))
            probe.release()

            W, H = raw_w, raw_h
            ROTATE_CODE = {90: cv2.ROTATE_90_CLOCKWISE, 270: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180}.get(rotate_deg)
            if rotate_deg in (90, 270): W, H = H, W

            dscale = self.detect_height / H
            dw = int(W * dscale)
            
            self.after(0, lambda: self._log(f"[Video] Dimension: {W}x{H}, Rotation: {rotate_deg}°"))
            
            frame_queue = queue.Queue(maxsize=128)
            
            def _reader():
                container = av.open(self.video_path)
                vs = container.streams.video[0]
                vs.codec_context.thread_type = "AUTO"
                vs.codec_context.thread_count = 0
                for i, frame in enumerate(container.decode(vs)):
                    if not self.is_running: break
                    if i % SAVE_PER == 0:
                        bgr = frame.to_ndarray(format="bgr24")
                        if ROTATE_CODE is not None:
                            bgr = cv2.rotate(bgr, ROTATE_CODE)
                        det = cv2.resize(bgr, (dw, self.detect_height), interpolation=cv2.INTER_LINEAR)
                        frame_queue.put((i, bgr, det))
                frame_queue.put(None)
                container.close()

            threading.Thread(target=_reader, daemon=True).start()

            def _detect_worker(item):
                f_id, bgr, det_img = item
                faces = detect_faces(det_img)
                if not faces: return None
                fobj = faces[0]
                bx1, by1 = int(fobj.bbox[0]/dscale), int(fobj.bbox[1]/dscale)
                bx2, by2 = int(fobj.bbox[2]/dscale), int(fobj.bbox[3]/dscale)
                fw, fh = bx2 - bx1, by2 - by1
                px, py = int(fw * PADDING_RATIO), int(fh * PADDING_RATIO)
                x1, x2 = max(bx1 - px, 0), min(bx2 + px, W)
                y1, y2 = max(by1 - py, 0), min(by2 + py, H)
                crop = bgr[y1:y2, x1:x2]
                if crop.shape[0] == 0 or crop.shape[1] == 0: return None
                return (f_id, cv2.resize(crop, (self.output_size, self.output_size)))

            results = []
            pending_crops = []
            total_processed = 0
            start_time = time.time()

            with ThreadPoolExecutor(max_workers=DETECT_WORKERS) as det_pool:
                futures = {}
                done = False
                while self.is_running:
                    try:
                        item = frame_queue.get(timeout=0.05)
                        if item is None: done = True
                        else:
                            total_processed += 1
                            fut = det_pool.submit(_detect_worker, item)
                            futures[fut] = item[0]
                            prog = min(1.0, (item[0] / max(1, total_video_frames)))
                            self.after(0, lambda p=prog: self.progressbar.set(p))
                    except queue.Empty: pass

                    finished = [f for f in list(futures) if f.done()]
                    for f in finished:
                        del futures[f]
                        res = f.result()
                        if res is not None: pending_crops.append(res)

                    while len(pending_crops) >= CLASSIFY_BATCH:
                        batch = pending_crops[:CLASSIFY_BATCH]
                        pending_crops = pending_crops[CLASSIFY_BATCH:]
                        crops = [c for _, c in batch]
                        preds = self._classify_batch(crops)
                        for (fid, _), (rp, fp) in zip(batch, preds):
                            verdict = "FAKE" if fp >= FAKE_THRESHOLD else "REAL"
                            self.after(0, lambda f=fid, r=rp, fk=fp, v=verdict: self._log(f"Frame {f:>5} | REAL: {r*100:>5.1f}% | FAKE: {fk*100:>5.1f}% | [{v}]"))
                            self.after(0, lambda f=fid, fk=fp: self._update_chart(f, fk))
                            results.append((fid, rp, fp))

                    if done and not futures: break

                if pending_crops and self.is_running:
                    crops = [c for _, c in pending_crops]
                    preds = self._classify_batch(crops)
                    for (fid, _), (rp, fp) in zip(pending_crops, preds):
                        verdict = "FAKE" if fp >= FAKE_THRESHOLD else "REAL"
                        self.after(0, lambda f=fid, r=rp, fk=fp, v=verdict: self._log(f"Frame {f:>5} | REAL: {r*100:>5.1f}% | FAKE: {fk*100:>5.1f}% | [{v}]"))
                        self.after(0, lambda f=fid, fk=fp: self._update_chart(f, fk))
                        results.append((fid, rp, fp))

            elapsed = time.time() - start_time
            if not self.is_running:
                self.after(0, lambda: self._log("[System] Analysis CANCELLED."))
            else:
                self.after(0, lambda: self.progressbar.set(1.0))
                if results:
                    avg_real = np.mean([r[1] for r in results]) * 100
                    avg_fake = np.mean([r[2] for r in results]) * 100
                    if avg_fake >= 70:
                        v_text, v_color = f"Classification: DEEPFAKE ({avg_fake:.1f}%)", "#c0392b"
                    elif avg_fake >= 50:
                        v_text, v_color = f"Classification: PROBABLE DEEPFAKE ({avg_fake:.1f}%)", "#d35400"
                    elif avg_fake >= 30:
                        v_text, v_color = f"Classification: INCONCLUSIVE (Fake {avg_fake:.1f}%)", "#f39c12"
                    else:
                        v_text, v_color = f"Classification: AUTHENTIC ({avg_real:.1f}%)", "#27ae60"

                    self.after(0, lambda: self.lbl_verdict.configure(text=v_text, fg_color=v_color, text_color="white"))
                    self.after(0, lambda: self._log(f"\n[Done] Processed {len(results)} faces in {elapsed:.1f}s ({len(results)/max(0.1,elapsed):.1f} fps)"))
                else:
                    self.after(0, lambda: self.lbl_verdict.configure(text="NO FACES DETECTED", fg_color="#7f8c8d"))

        except Exception as e:
            self.after(0, lambda: self._log(f"[ERROR] Pipeline failed: {str(e)}"))
        finally:
            self.is_running = False
            self.after(0, self._on_models_loaded)

if __name__ == "__main__":
    app = DeepFakeApp()
    app.mainloop()
