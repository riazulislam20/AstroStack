"""AstroStack user interface."""
from pathlib import Path
from io import BytesIO
import json
import os
import re
import numpy as np
import sys
import time
import uuid
import subprocess
import tempfile
import urllib.parse
import urllib.request
from scipy.ndimage import gaussian_filter
from PySide6.QtCore import Qt, QThread, Signal, QSize, QTimer, QEvent, QPointF, QRectF
from PySide6.QtGui import QImage, QPixmap, QColor, QPainter, QNativeGestureEvent, QDesktopServices
from PySide6.QtCore import QUrl
from PySide6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFrame, QTableWidget, QTableWidgetItem, QFileDialog, QComboBox, QDoubleSpinBox, QProgressBar,
    QStackedWidget, QCheckBox, QMessageBox, QSplitter, QHeaderView, QAbstractItemView, QScrollArea,
    QTabWidget, QFormLayout, QSlider, QPinchGesture, QInputDialog, QLineEdit)
from engine import (Frame, RAW_EXTENSIONS, FIT_EXTENSIONS, JPEG_EXTENSIONS, IMAGE_EXTENSIONS,
                    display_plane, stretch, render_stacked, stack_frames, save_stack,
                    remove_stars, round_stars, load_composite_image, combine_star_layers)

STYLE = """
QWidget { background:#11151b; color:#dce2eb; font-family:'Segoe UI'; font-size:10pt; }
QMainWindow { background:#0d1117; }
QFrame#sidebar { background:#0e1218; border-right:1px solid #252c36; }
QFrame#topbar, QFrame#panel { background:#151a22; border:1px solid #252d38; border-radius:9px; }
QLabel#brand { color:#eef4fb; font-size:16pt; font-weight:700; }
QLabel#eyebrow { color:#8290a3; font-size:8pt; font-weight:700; letter-spacing:1px; }
QLabel#title { color:#f0f4fa; font-size:20pt; font-weight:650; }
QLabel#muted { color:#8592a3; }
QPushButton { background:#202833; border:1px solid #303b49; border-radius:6px; padding:8px 12px; color:#e3e9f1; }
QPushButton:hover { background:#293544; border-color:#43546a; }
QPushButton:disabled { background:#1b222b; border-color:#2c3541; color:#aab5c3; }
QPushButton:checked { background:#173e3b; border-color:#277c70; color:#75e0c4; }
QPushButton#primary { background:#16a085; color:#071c1a; font-weight:700; border:0; padding:10px 16px; }
QPushButton#primary:hover { background:#27b79b; }
QPushButton#nav { text-align:left; padding:11px 14px; background:transparent; border-color:transparent; color:#9ba8b8; }
QPushButton#nav:checked { background:#1d2930; color:#75e0c4; border-color:#263d3a; }
QTableWidget { background:#12171e; border:1px solid #29313c; border-radius:7px; gridline-color:#222a34; selection-background-color:#21443f; }
QHeaderView::section { background:#191f28; color:#9ca8b8; padding:8px; border:0; border-bottom:1px solid #2b3440; }
QComboBox, QDoubleSpinBox { background:#11171e; border:1px solid #303a47; border-radius:5px; padding:7px; }
QTabWidget::pane { border:1px solid #29313c; border-radius:6px; background:#12171e; }
QTabBar::tab { background:#11171e; color:#929eae; padding:9px 12px; border:1px solid #29313c; }
QTabBar::tab:selected { background:#1a282a; color:#7be0c3; border-bottom-color:#1a282a; }
QCheckBox { spacing:8px; padding:4px 2px; }
QCheckBox::indicator { width:16px; height:16px; }
QSlider::groove:horizontal { height:5px; background:#293441; border-radius:2px; }
QSlider::sub-page:horizontal { background:#20ac91; border-radius:2px; }
QSlider::handle:horizontal { width:15px; margin:-6px 0; border-radius:7px; background:#78dfc2; }
QProgressBar { border:0; background:#252d37; border-radius:4px; height:15px; text-align:center; color:#e3e9f1; font-size:8pt; }
QProgressBar::chunk { background:#21b99a; border-radius:4px; }
QScrollArea { border:0; }
"""


class Worker(QThread):
    progress = Signal(int, str)
    preview = Signal(object, int, str)
    done = Signal(object, int, object, object)
    failed = Signal(str)
    def __init__(self, frames, ref, method, sigma, calibration, correct_stars, profile, auto_correct, mask_transients):
        super().__init__(); self.frames, self.ref, self.method, self.sigma, self.calibration, self.correct_stars, self.profile, self.auto_correct, self.mask_transients = frames, ref, method, sigma, calibration, correct_stars, profile, auto_correct, mask_transients
    def run(self):
        try:
            result = stack_frames(self.frames, self.ref, self.method, self.sigma, self.calibration,
                                  lambda v, s: self.progress.emit(v, s), self.correct_stars,
                                  lambda image,count: self.preview.emit(image,count,""),self.profile,self.auto_correct,self.mask_transients)
            self.done.emit(*result)
        except Exception as e: self.failed.emit(str(e))


class BatchWorker(QThread):
    progress = Signal(int, str)
    preview = Signal(object, int, str)
    done = Signal(object)
    failed = Signal(str)
    def __init__(self,frames,method,sigma,calibration,correct_stars,profile,auto_correct,mask_transients):
        super().__init__(); self.frames=frames; self.method=method; self.sigma=sigma; self.calibration=calibration; self.correct_stars=correct_stars; self.profile=profile; self.auto_correct=auto_correct; self.mask_transients=mask_transients
    def run(self):
        lights=[f for f in self.frames if f.kind=='Light' and f.enabled]
        groups={}
        for frame in lights:
            header=frame.header or {}
            key=str(header.get('FILTER') or header.get('FILTERID') or 'Unfiltered').strip()
            groups.setdefault(key,[]).append(frame)
        results={}; errors=[]; names=list(groups)
        try:
            for i,name in enumerate(names):
                self.progress.emit(int(i*100/max(len(names),1)),f'Integrating group {name} ({i+1}/{len(names)})')
                try:
                    result=stack_frames(groups[name],-1,self.method,self.sigma,self.calibration,
                        lambda v,s,idx=i,n=name:self.progress.emit(int((idx*100+v)/len(names)),f'{n} · {s}'),self.correct_stars,
                        lambda image,count,n=name:self.preview.emit(image,count,n),self.profile,self.auto_correct,self.mask_transients)
                    results[name]=result; errors.extend([f'{name}: {err}' for err in result[2]])
                except Exception as exc: errors.append(f'{name}: {exc}')
            if not results: raise RuntimeError('No filter groups integrated. '+'; '.join(errors[:6]))
            self.done.emit({"groups":results,"errors":errors})
        except Exception as exc: self.failed.emit(str(exc))


class ValueSlider(QWidget):
    valueChanged = Signal(float)
    def __init__(self, minimum, maximum, value, step, suffix="", decimals=2):
        super().__init__(); self.scale=round(1/step); self.minimum=minimum; self.suffix=suffix; self.decimals=decimals
        row=QHBoxLayout(self); row.setContentsMargins(0,0,0,0); row.setSpacing(10)
        self.slider=QSlider(Qt.Horizontal); self.slider.setRange(round(minimum*self.scale),round(maximum*self.scale)); self.slider.setValue(round(value*self.scale)); row.addWidget(self.slider,1)
        self.value_label=QLabel(); self.value_label.setMinimumWidth(48); self.value_label.setAlignment(Qt.AlignRight|Qt.AlignVCenter); row.addWidget(self.value_label)
        self.slider.valueChanged.connect(self._changed); self._changed(self.slider.value())
    def _changed(self, raw):
        value=raw/self.scale; self.value_label.setText(f"{value:.{self.decimals}f}{self.suffix}"); self.valueChanged.emit(value)
    def value(self): return self.slider.value()/self.scale
    def setValue(self,value): self.slider.setValue(round(float(value)*self.scale))


class PreviewWorker(QThread):
    rendered = Signal(int, object, float, float)
    failed = Signal(int, str)
    def __init__(self, generation, data, settings):
        super().__init__(); self.generation=generation; self.data=data; self.settings=settings
    def run(self):
        try:
            preview=preview_sized(self.data)
            rendered=render_stacked(preview,self.settings["auto_stretch"],self.settings["color_enhance"],
                                    self.settings["auto_dark"],self.settings["denoise"],self.settings["options"])
            finite=preview[np.isfinite(preview)]; lo,hi=np.percentile(finite,[0.1,99.9]) if finite.size else (float('nan'),float('nan'))
            self.rendered.emit(self.generation,rendered,float(lo),float(hi))
        except Exception as exc: self.failed.emit(self.generation,str(exc))


class FrameScanWorker(QThread):
    frame_loaded = Signal(object, str, object)
    progress = Signal(int, int)
    def __init__(self, frames): super().__init__(); self.frames=frames
    def run(self):
        for index,frame in enumerate(self.frames):
            try:
                data=frame.load(); preview=preview_sized(data,480); frame.shape=data.shape; frame.preview=preview; frame.data=None
                self.frame_loaded.emit(frame,"",preview)
            except Exception as exc: self.frame_loaded.emit(frame,str(exc),None)
            self.progress.emit(index+1,len(self.frames))


class ImageLoadWorker(QThread):
    loaded = Signal(object, object, str)
    failed = Signal(str)
    def __init__(self,path): super().__init__(); self.path=path
    def run(self):
        try:
            frame=Frame(self.path,'Light'); self.loaded.emit(frame.load(),frame.header,self.path)
        except Exception as exc: self.failed.emit(str(exc))


class ExportWorker(QThread):
    saved = Signal(str)
    failed = Signal(str)
    def __init__(self,path,data,header,fmt,settings):
        super().__init__(); self.path=path; self.data=data; self.header=header; self.fmt=fmt; self.settings=settings
    def run(self):
        try:
            save_stack(self.path,self.data,self.header,self.fmt,self.settings.get("auto_stretch",False),
                       self.settings.get("color_enhance",False),self.settings.get("auto_dark",False),self.settings.get("denoise",False),self.settings.get("options",{}))
            self.saved.emit(self.path)
        except Exception as exc: self.failed.emit(str(exc))


class StarRemovalWorker(QThread):
    removed = Signal(object, object, object, int, str)
    failed = Signal(str)
    def __init__(self,data,strength): super().__init__(); self.data=data; self.strength=strength
    def run(self):
        try:
            rectified,note=round_stars(self.data)
            starless,count,mask=remove_stars(rectified,self.strength)
            if count:
                feather=np.clip(gaussian_filter(mask.astype(np.float32),sigma=0.8),0,1)
            else:
                feather=np.zeros(np.asarray(display_plane(rectified)).shape[:2],dtype=np.float32)
            self.removed.emit(np.asarray(starless,dtype=np.float32),np.asarray(display_plane(rectified),dtype=np.float32),feather,count,note)
        except Exception as exc: self.failed.emit(str(exc))


class StarNetWorker(QThread):
    removed = Signal(object, object, object, str)
    failed = Signal(str)
    def __init__(self,data,executable): super().__init__(); self.data=data; self.executable=executable
    def run(self):
        try:
            source=np.asarray(display_plane(self.data),dtype=np.float32)
            finite=source[np.isfinite(source)]
            if not finite.size: raise ValueError('The image has no finite pixels to process.')
            low=float(np.min(finite)); high=float(np.max(finite)); span=high-low
            if span<=1e-12: raise ValueError('The image has no useful contrast for AI star removal.')
            clean=np.where(np.isfinite(source),source,low).astype(np.float32)
            normalized=np.clip((clean-low)/span,0,1)
            with tempfile.TemporaryDirectory(prefix='astrostack-starnet-') as temp:
                root=Path(temp); input_path=root/'input.fits'; starless_path=root/'starless.fits'; mask_path=root/'star-mask.fits'
                save_stack(input_path,normalized,{},'FITS32')
                command=[self.executable,'--input',str(input_path),'--output',str(starless_path),
                         '--mask',str(mask_path),'--linear','--machine-progress']
                result=subprocess.run(command,capture_output=True,text=True,timeout=2400)
                if result.returncode!=0:
                    detail=(result.stderr or result.stdout or '').strip()
                    raise RuntimeError('StarNet2 failed'+(f':\n{detail[-3500:]}' if detail else '.'))
                if not starless_path.is_file() or not mask_path.is_file():
                    raise RuntimeError('StarNet2 finished without writing its starless image and star mask.')
                starless_norm,_=load_composite_image(starless_path)
                difference,_=load_composite_image(mask_path)
                if starless_norm.shape[:2]!=source.shape[:2] or difference.shape[:2]!=source.shape[:2]:
                    raise RuntimeError('StarNet2 returned image dimensions that do not match the input.')
                starless=starless_norm*span+low
                if difference.ndim==3: difference=np.max(difference[...,:3],axis=-1)
                difference=np.maximum(np.nan_to_num(difference,nan=0.0),0)
                positives=difference[difference>0]
                if not positives.size: raise RuntimeError('StarNet2 returned an empty star mask.')
                scale=max(float(np.percentile(positives,99.5))*0.25,1e-8)
                alpha=np.clip(difference/scale,0,1).astype(np.float32)
                alpha=np.clip(gaussian_filter(alpha,sigma=0.8),0,1)
                rectified,note=round_stars(source)
                self.removed.emit(starless,np.asarray(display_plane(rectified),dtype=np.float32),alpha,note)
        except subprocess.TimeoutExpired:
            self.failed.emit('StarNet2 did not finish within 40 minutes. Try a smaller image or disable 2× processing in its options.')
        except Exception as exc: self.failed.emit(str(exc))


class GraXpertDenoiseWorker(QThread):
    denoised = Signal(object)
    failed = Signal(str)
    progress = Signal(int, str)
    def __init__(self,data,header,executable,strength,use_gpu=False):
        super().__init__(); self.data=data; self.header=header; self.executable=executable; self.strength=strength; self.use_gpu=bool(use_gpu)
    def run(self):
        try:
            with tempfile.TemporaryDirectory(prefix='astrostack-graxpert-') as temp:
                root=Path(temp); input_path=root/'starless.fits'; output_base=root/'denoised';
                self.progress.emit(-1,'Preparing image for GraXpert…')
                save_stack(input_path,self.data,self.header,'FITS32')
                local_appdata=Path(os.environ.get('LOCALAPPDATA',str(Path.home()/'AppData'/'Local')))
                log_path=local_appdata/'GraXpert'/'GraXpert'/'Logs'/'graxpert.log'
                try: log_offset=log_path.stat().st_size
                except OSError: log_offset=0
                batch_size='1' if self.use_gpu else '4'
                command=[self.executable,str(input_path),'-cli','-cmd','denoising','-output',str(output_base),
                         '-strength',f'{self.strength:.2f}','-batch_size',batch_size,
                         '-gpu','true' if self.use_gpu else 'false']
                process=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                self.progress.emit(-1,'Starting GraXpert…')
                run_log=[]
                def read_new_log_lines():
                    nonlocal log_offset
                    if not log_path.is_file(): return []
                    try:
                        size=log_path.stat().st_size
                        if size<log_offset: log_offset=0
                        if size==log_offset: return []
                        with log_path.open('r',encoding='utf-8',errors='replace') as stream:
                            stream.seek(log_offset); chunk=stream.read(); log_offset=stream.tell()
                        return chunk.splitlines()
                    except OSError: return []
                started=time.monotonic()
                while process.poll() is None:
                    if time.monotonic()-started>2400:
                        process.kill(); process.wait()
                        raise TimeoutError('GraXpert AI denoise exceeded 40 minutes and was stopped.')
                    for line in read_new_log_lines():
                        line=line.strip()
                        if not line: continue
                        run_log.append(line)
                        if len(run_log)>40: del run_log[:-40]
                        lower=line.lower()
                        if 'not found locally, downloading' in lower:
                            self.progress.emit(-1,'Downloading GraXpert denoise model…')
                        elif 'download successful' in lower:
                            self.progress.emit(-1,'GraXpert model ready')
                        elif 'starting denoising' in lower:
                            self.progress.emit(-1,'Loading denoising model…')
                        elif 'used inference providers' in lower:
                            device='GPU' if 'dmlexecutionprovider' in lower or 'cudaexecutionprovider' in lower else 'CPU'
                            self.progress.emit(-1,f'GraXpert inference · {device}')
                        match=re.search(r'Progress:\s*(\d+)%',line,re.IGNORECASE)
                        if match:
                            percent=max(0,min(99,int(match.group(1))))
                            self.progress.emit(percent,f'GraXpert denoising · {percent}%')
                        if 'finished denoising' in lower:
                            self.progress.emit(99,'Saving denoised image…')
                    time.sleep(.5)
                return_code=process.wait()
                for line in read_new_log_lines():
                    line=line.strip()
                    if line:
                        run_log.append(line)
                        if len(run_log)>40: del run_log[:-40]
                output_path=next((candidate for candidate in (root/'denoised.fits',root/'denoised.fit',root/'denoised.fts') if candidate.is_file()),None)
                if return_code!=0 or output_path is None:
                    detail='\n'.join(run_log[-18:]).strip()
                    gpu_crash=self.use_gpu and any('dmlexecutionprovider' in line.lower() for line in run_log)
                    guidance=('\n\nGraXpert started DirectML GPU inference but did not finish. Turn off “Use GPU acceleration” and retry with CPU processing.' if gpu_crash else '')
                    raise RuntimeError(f'GraXpert AI denoise failed (exit code {return_code}) or did not write an output image.'+guidance+
                        ('\n\nCheck internet access on first use and review %LOCALAPPDATA%\\GraXpert\\GraXpert\\Logs.'+
                         (f'\n\nRecent GraXpert log:\n{detail[-2200:]}' if detail else '')))
                denoised,_=load_composite_image(output_path)
                if denoised.shape[:2]!=np.asarray(self.data).shape[:2]:
                    raise RuntimeError('GraXpert returned image dimensions that do not match the starless image.')
                self.denoised.emit(denoised)
        except TimeoutError as exc:
            self.failed.emit(str(exc))
        except Exception as exc: self.failed.emit(str(exc))


class StarLayerSaveWorker(QThread):
    saved=Signal(str)
    failed=Signal(str)
    def __init__(self,path,data,mask): super().__init__(); self.path=path; self.data=data; self.mask=mask
    def run(self):
        try:
            import tifffile
            rgb=np.asarray(display_plane(self.data),dtype=np.float32)
            if rgb.ndim==2: rgb=np.repeat(rgb[...,None],3,axis=-1)
            rgb=rgb[...,:3]
            alpha=np.asarray(self.mask,dtype=np.float32)
            if alpha.ndim==3: alpha=alpha[...,0]
            if alpha.shape!=rgb.shape[:2]: raise ValueError('The star mask dimensions do not match the star image.')
            rgba=np.concatenate([rgb,np.clip(alpha,0,1)[...,None]],axis=-1)
            tifffile.imwrite(self.path,rgba,photometric='rgb',planarconfig='contig',extrasamples='unassalpha',metadata={'axes':'YXS'})
            self.saved.emit(self.path)
        except Exception as exc: self.failed.emit(str(exc))


class CompositeWorker(QThread):
    combined=Signal(object,object,str)
    failed=Signal(str)
    def __init__(self,background_path,star_path): super().__init__(); self.background_path=background_path; self.star_path=star_path
    def run(self):
        try:
            background,header=load_composite_image(self.background_path)
            stars,_=load_composite_image(self.star_path)
            self.combined.emit(combine_star_layers(background,stars),header,self.background_path)
        except Exception as exc: self.failed.emit(str(exc))


class AstrometryWorker(QThread):
    progress = Signal(str)
    solved = Signal(object, object)
    failed = Signal(str)

    def __init__(self, data, settings, api_key):
        super().__init__(); self.data = data; self.settings = settings; self.api_key = api_key

    @staticmethod
    def _request_json(url, payload=None, timeout=40):
        body = None if payload is None else urllib.parse.urlencode({"request-json": json.dumps(payload)}).encode("utf-8")
        request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/x-www-form-urlencoded"} if body else {})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def _wait_for_job(self, submission_id):
        base = "https://nova.astrometry.net/api"
        job_id = None
        self.progress.emit("Waiting for Astrometry.net plate solve…")
        for _ in range(90):
            submission = self._request_json(f"{base}/submissions/{submission_id}")
            jobs = submission.get("jobs") or []
            if jobs:
                job_id = jobs[-1]
                break
            time.sleep(3)
        if job_id is None:
            raise RuntimeError("Astrometry.net did not start the solve in time. Try again later.")

        for _ in range(120):
            status = self._request_json(f"{base}/jobs/{job_id}")
            state = str(status.get("status", "")).lower()
            if state == "success":
                return job_id
            if state in ("failure", "error"):
                raise RuntimeError("Astrometry.net could not solve this image. Try a wider field or a less cropped preview.")
            time.sleep(3)
        raise RuntimeError("Plate solving took too long. Try again later.")

    def run(self):
        try:
            from PIL import Image
            base = "https://nova.astrometry.net/api"
            self.progress.emit("Preparing the reduced preview…")
            preview = preview_sized(self.data)
            self.preview = render_stacked(preview, self.settings["auto_stretch"], self.settings["color_enhance"],
                self.settings["auto_dark"], self.settings["denoise"], self.settings["options"])
            self.progress.emit("Signing in to Astrometry.net…")
            login = self._request_json(f"{base}/login", {"apikey": self.api_key})
            if login.get("status") != "success" or not login.get("session"):
                raise RuntimeError(login.get("message") or "Astrometry.net rejected the API key.")

            displayed = np.flipud(self.preview)
            if displayed.ndim == 2:
                displayed = np.repeat(displayed[..., None], 3, axis=2)
            jpeg = BytesIO()
            Image.fromarray(np.ascontiguousarray(displayed[..., :3]), "RGB").save(jpeg, format="JPEG", quality=92, optimize=True)
            boundary = "----AstroStack" + uuid.uuid4().hex
            options = {"session": login["session"], "publicly_visible": "n",
                       "allow_commercial_use": "d", "allow_modifications": "d"}
            parts = [
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"request-json\"\r\nContent-Type: text/plain\r\n\r\n".encode(),
                json.dumps(options).encode("utf-8"), b"\r\n",
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"astrostack-preview.jpg\"\r\nContent-Type: application/octet-stream\r\n\r\n".encode(),
                jpeg.getvalue(), b"\r\n", f"--{boundary}--\r\n".encode()
            ]
            request = urllib.request.Request(f"{base}/upload", data=b"".join(parts),
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
            self.progress.emit("Uploading reduced preview for plate solving…")
            with urllib.request.urlopen(request, timeout=90) as response:
                submitted = json.loads(response.read().decode("utf-8"))
            if submitted.get("status") != "success" or not submitted.get("subid"):
                raise RuntimeError(submitted.get("errormessage") or submitted.get("message") or "Astrometry.net rejected the preview.")

            job_id = self._wait_for_job(submitted["subid"])
            self.progress.emit("Reading catalog object labels…")
            annotations = self._request_json(f"{base}/jobs/{job_id}/annotations/").get("annotations", [])
            calibration = self._request_json(f"{base}/jobs/{job_id}/calibration/")
            height, width = self.preview.shape[:2]
            labels = []
            for item in annotations:
                names = item.get("names") or []
                if not names:
                    continue
                try:
                    px = float(item["pixelx"])
                    py = float(item["pixely"])
                except (KeyError, TypeError, ValueError):
                    continue
                # Astrometry returns FITS-style one-based, bottom-left image coordinates.
                x = (px - 1.0) / max(width - 1, 1)
                y = (height - py) / max(height - 1, 1)
                if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                    labels.append({"x": x, "y": y, "name": str(names[0]), "type": str(item.get("type", ""))})
            self.solved.emit(labels, calibration)
        except Exception as exc:
            self.failed.emit(str(exc))


def preview_sized(data, limit=900):
    preview=display_plane(data)
    stride=max(1,int(np.ceil(max(preview.shape[:2])/limit)))
    if preview.ndim==2: return preview[::stride,::stride]
    return preview[::stride,::stride,:]


class ImageView(QLabel):
    zoomChanged = Signal(float)
    def __init__(self):
        super().__init__(); self.setAlignment(Qt.AlignCenter); self.setMinimumSize(500, 350)
        self.setStyleSheet("background:#090c11;border:1px solid #252d38;border-radius:8px;")
        self.setText("Drop light frames here\n\nFITS, camera RAW and JPEG are supported for stacking.")
        self.setAcceptDrops(True); self.setMouseTracking(True); self.grabGesture(Qt.PinchGesture)
        self._pix = None; self._arr = None; self.zoom_factor=0.0; self._pan=QPointF(0,0); self._drag_pos=None
        self._overlays=[]
        self._minimum_zoom=0.08; self._maximum_zoom=8.0
    def set_image(self, data, auto_stretch=True, color_enhance=False, rendered=False):
        previous_size=self._pix.size() if self._pix is not None else None
        a = np.asarray(data, dtype=np.uint8) if rendered else stretch(data, auto=auto_stretch, color_enhance=color_enhance)
        if a.ndim == 2:
            rgb = np.repeat(a[..., None], 3, axis=2)
        else: rgb = a[..., :3]
        rgb = np.ascontiguousarray(np.flipud(rgb))
        h,w,_ = rgb.shape
        q = QImage(rgb.data, w, h, 3*w, QImage.Format_RGB888).copy()
        self._pix = QPixmap.fromImage(q); self._arr = data
        if previous_size is None or previous_size!=self._pix.size(): self._pan=QPointF(0,0)
        self.setText(''); self._refresh(); self._update_cursor()
    def _fit_scale(self):
        if self._pix is None or self._pix.width()<=0 or self._pix.height()<=0: return 1.0
        target=self.size()-QSize(24,24)
        return max(0.01,min(target.width()/self._pix.width(),target.height()/self._pix.height()))
    def _current_scale(self): return self._fit_scale() if self.zoom_factor<=0 else self.zoom_factor
    def _update_cursor(self):
        if self._pix is not None and self._current_scale()>self._fit_scale()*1.001: self.setCursor(Qt.OpenHandCursor)
        else: self.setCursor(Qt.ArrowCursor)
    def _refresh(self):
        self.update()
    def paintEvent(self,event):
        super().paintEvent(event)
        if self._pix is None: return
        scale=self._current_scale()
        width=self._pix.width()*scale; height=self._pix.height()*scale
        center=QPointF(self.width()/2.0+self._pan.x(),self.height()/2.0+self._pan.y())
        target=QRectF(center.x()-width/2,center.y()-height/2,width,height)
        painter=QPainter(self); painter.setRenderHint(QPainter.SmoothPixmapTransform,True)
        painter.drawPixmap(target,self._pix,QRectF(self._pix.rect()))
        if self._overlays:
            painter.setRenderHint(QPainter.Antialiasing, True)
            painter.setPen(QColor("#70e2c4"))
            painter.setBrush(QColor(8, 15, 19, 205))
            for item in self._overlays:
                point_x = target.left() + float(item["x"]) * width
                point_y = target.top() + float(item["y"]) * height
                painter.drawEllipse(QPointF(point_x, point_y), 5.0, 5.0)
                label = str(item.get("name", "Object"))
                rect = QRectF(point_x + 8, point_y - 11, min(230, max(66, len(label) * 7 + 18)), 22)
                painter.drawRoundedRect(rect, 4, 4)
                painter.setPen(QColor("#e9fff8"))
                painter.drawText(rect.adjusted(6, 0, -4, 0), Qt.AlignVCenter | Qt.AlignLeft, label)
                painter.setPen(QColor("#70e2c4"))
                painter.setBrush(QColor(8, 15, 19, 205))
        painter.end()
    def set_overlays(self, overlays):
        self._overlays = list(overlays or [])[:80]
        self._refresh()
    def set_zoom(self,mode):
        try: self.zoom_factor=0.0 if mode=='Fit' else max(self._minimum_zoom,min(self._maximum_zoom,float(mode.rstrip('%'))/100))
        except (TypeError,ValueError): self.zoom_factor=0.0
        self._pan=QPointF(0,0)
        self._refresh(); self._update_cursor()
    def _zoom_at(self,position,factor):
        if self._pix is None: return
        factor=float(factor)
        if not np.isfinite(factor) or factor<=0: return
        point=QPointF(position); center=QPointF(self.width()/2.0,self.height()/2.0)
        old_scale=self._current_scale(); new_scale=max(self._minimum_zoom,min(self._maximum_zoom,old_scale*factor))
        if abs(new_scale-old_scale)<1e-5: return
        ratio=new_scale/old_scale
        self._pan=QPointF(point.x()-center.x()-(point.x()-center.x()-self._pan.x())*ratio,
                          point.y()-center.y()-(point.y()-center.y()-self._pan.y())*ratio)
        self.zoom_factor=new_scale; self._refresh(); self._update_cursor(); self.zoomChanged.emit(new_scale*100.0)
    def wheelEvent(self,event):
        delta=event.angleDelta().y()
        if delta==0: delta=event.pixelDelta().y()*3.0
        if delta:
            self._zoom_at(event.position(),1.2**(delta/120.0)); event.accept(); return
        super().wheelEvent(event)
    def event(self,event):
        if event.type()==QEvent.Gesture:
            pinch=event.gesture(Qt.PinchGesture)
            if pinch is not None:
                self._zoom_at(pinch.centerPoint(),pinch.scaleFactor()); event.accept(); return True
        elif event.type()==QEvent.NativeGesture:
            native=event
            if isinstance(native,QNativeGestureEvent) and native.gestureType()==Qt.NativeGestureType.ZoomNativeGesture:
                self._zoom_at(native.position(),1.0+float(native.value())); event.accept(); return True
        return super().event(event)
    def mousePressEvent(self,event):
        if event.button()==Qt.LeftButton and self._pix is not None and self._current_scale()>self._fit_scale()*1.001:
            self._drag_pos=event.position(); self.setCursor(Qt.ClosedHandCursor); event.accept(); return
        super().mousePressEvent(event)
    def mouseMoveEvent(self,event):
        if self._drag_pos is not None:
            pos=event.position(); delta=pos-self._drag_pos; self._pan+=delta; self._drag_pos=pos; self._refresh(); event.accept(); return
        super().mouseMoveEvent(event)
    def mouseReleaseEvent(self,event):
        if event.button()==Qt.LeftButton and self._drag_pos is not None:
            self._drag_pos=None; self._update_cursor(); event.accept(); return
        super().mouseReleaseEvent(event)
    def resizeEvent(self, e): super().resizeEvent(e); self._refresh(); self._update_cursor()
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls(): e.acceptProposedAction()
    def dropEvent(self, e):
        self.window().add_paths([u.toLocalFile() for u in e.mimeData().urls()]); e.acceptProposedAction()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__(); self.setWindowTitle("AstroStack · Deep Sky Processing"); self.resize(1440, 900); self.setMinimumSize(1120, 720)
        self.frames=[]; self.calibrations={"Bias":[],"Dark":[],"Flat":[]}; self.output=None; self.output_header=None; self.group_results={}; self._frame_previews={}
        self.original_output=None; self.original_header=None; self.starless_mode=False
        self.starless_output=None; self.rectified_star_output=None; self.star_mask_output=None
        self.astrometry_annotations=[]; self.astrometry_worker=None
        self._live_preview_limits=None
        self.result_visible=False
        self._preview_generation=0; self._preview_worker=None; self._preview_pending=False
        self._preview_timer=QTimer(self); self._preview_timer.setSingleShot(True); self._preview_timer.setInterval(140); self._preview_timer.timeout.connect(self._dispatch_preview)
        self._frames_loading=set(); self._scan_workers=[]
        self.setStyleSheet(STYLE)
        root=QWidget(); outer=QHBoxLayout(root); outer.setContentsMargins(0,0,0,0); outer.setSpacing(0)
        outer.addWidget(self._sidebar())
        content=QWidget(); c=QVBoxLayout(content); c.setContentsMargins(24,20,24,20); c.setSpacing(16)
        c.addWidget(self._topbar())
        self.pages=QStackedWidget(); self.pages.addWidget(self._workspace()); self.pages.addWidget(self._calibration_page()); self.pages.addWidget(self._develop_page()); self.pages.addWidget(self._export_page()); c.addWidget(self.pages,1)
        outer.addWidget(content,1); self.setCentralWidget(root)

    def _sidebar(self):
        s=QFrame(); s.setObjectName('sidebar'); s.setFixedWidth(225); l=QVBoxLayout(s); l.setContentsMargins(16,22,16,18); l.setSpacing(8)
        b=QLabel('✦  ASTROSTACK'); b.setObjectName('brand'); l.addWidget(b)
        sub=QLabel('DEEP SKY WORKBENCH'); sub.setObjectName('eyebrow'); l.addWidget(sub); l.addSpacing(25)
        self.nav=[]
        for label in ('1   Integrate','2   Calibration','3   Develop','4   Export'):
            btn=QPushButton(label); btn.setObjectName('nav'); btn.setCheckable(True)
            btn.clicked.connect(lambda checked, i=len(self.nav): self.navigate(i)); self.nav.append(btn); l.addWidget(btn)
        self.nav[0].setChecked(True); l.addStretch()
        q=QLabel('YOUR WORKFLOW\nFrames → Stack → Develop → Export'); q.setObjectName('muted'); q.setWordWrap(True); l.addWidget(q)
        return s

    def _topbar(self):
        f=QFrame(); f.setObjectName('topbar'); l=QHBoxLayout(f); l.setContentsMargins(16,10,16,10)
        info=QWidget(); info_layout=QVBoxLayout(info); info_layout.setContentsMargins(0,0,0,0); info_layout.setSpacing(3)
        self.status=QLabel('●  Ready'); self.status.setStyleSheet('color:#71d8bc;font-weight:600;'); info_layout.addWidget(self.status)
        progress_row=QHBoxLayout(); progress_row.setContentsMargins(0,0,0,0); progress_row.setSpacing(8)
        self.proglabel=QLabel('Ready'); self.proglabel.setObjectName('muted'); self.proglabel.setMaximumWidth(240); self.proglabel.setMinimumWidth(90); progress_row.addWidget(self.proglabel)
        self.progress=QProgressBar(); self.progress.setRange(0,100); self.progress.setValue(0); self.progress.setTextVisible(True); self.progress.setFormat('%p%'); self.progress.setFixedWidth(155); self.progress.setToolTip('Live integration progress'); progress_row.addWidget(self.progress)
        progress_row.addStretch(); info_layout.addLayout(progress_row); l.addWidget(info,1)
        self.open_btn=QPushButton('Open image'); self.open_btn.setMinimumHeight(36); self.open_btn.setAccessibleName('Open image'); self.open_btn.setToolTip('Open an existing FITS, TIFF, JPEG or PNG image in Develop'); self.open_btn.clicked.connect(self.open_existing); l.addWidget(self.open_btn)
        self.run_btn=QPushButton('Run integration'); self.run_btn.setObjectName('primary'); self.run_btn.setMinimumHeight(36); self.run_btn.setAccessibleName('Run integration'); self.run_btn.setToolTip('Align and stack the selected light frames'); self.run_btn.clicked.connect(self.run_stack); l.addWidget(self.run_btn)
        self.top_export_btn=QPushButton('Export image'); self.top_export_btn.setMinimumHeight(36); self.top_export_btn.setAccessibleName('Export image'); self.top_export_btn.setToolTip('Choose an output format and save the current image'); self.top_export_btn.clicked.connect(lambda:self.navigate(3)); l.addWidget(self.top_export_btn)
        return f

    def _workspace(self):
        w=QWidget(); l=QVBoxLayout(w); l.setContentsMargins(0,0,0,0); l.setSpacing(16)
        head=QHBoxLayout(); titles=QVBoxLayout(); e=QLabel('STEP 1  /  STACK'); e.setObjectName('eyebrow'); titles.addWidget(e)
        t=QLabel('Add your frames'); t.setObjectName('title'); titles.addWidget(t)
        subtitle=QLabel('Choose light frames, add calibration if available, then run the stack.'); subtitle.setObjectName('muted'); titles.addWidget(subtitle); head.addLayout(titles); head.addStretch()
        self.count=QLabel('0 light frames'); self.count.setObjectName('muted'); head.addWidget(self.count,0,Qt.AlignBottom); l.addLayout(head)
        split=QSplitter(Qt.Horizontal); split.setChildrenCollapsible(False)
        left=QWidget(); ll=QVBoxLayout(left); ll.setContentsMargins(0,0,0,0); ll.setSpacing(12)
        preview=QFrame(); preview.setObjectName('panel'); pl=QVBoxLayout(preview); pl.setContentsMargins(12,12,12,12)
        bar=QHBoxLayout(); tag=QLabel('IMAGE VIEW'); tag.setObjectName('eyebrow'); bar.addWidget(tag)
        bar.addStretch(); self.viewlabel=QLabel('No image'); self.viewlabel.setObjectName('muted'); bar.addWidget(self.viewlabel)
        self.image_zoom=QComboBox(); self.image_zoom.addItems(['Fit','25%','50%','75%','100%','125%','150%','200%','300%','400%','600%','800%']); self.image_zoom.setToolTip('Mouse wheel or pinch zooms around the pointer. Drag to pan.'); bar.addWidget(self.image_zoom); pl.addLayout(bar)
        self.image=ImageView(); self.image_zoom.currentTextChanged.connect(self.image.set_zoom); self.image.zoomChanged.connect(lambda value:self._sync_zoom_combo(self.image_zoom,value)); pl.addWidget(self.image,1); ll.addWidget(preview,1)
        frames=QFrame(); frames.setObjectName('panel'); fl=QVBoxLayout(frames); fl.setContentsMargins(12,10,12,10)
        input_label=QLabel('INPUT FRAMES'); input_label.setObjectName('eyebrow'); fl.addWidget(input_label)
        input_row=QHBoxLayout()
        self.input_buttons=[]
        for kind,caption in [('Light','Add lights'),('Dark','Add darks'),('Bias','Add biases'),('Flat','Add flats')]:
            btn=QPushButton(caption); btn.setMinimumHeight(36); btn.setToolTip(f'Add {kind.lower()} frames from files')
            btn.clicked.connect(self.add_lights if kind=='Light' else lambda checked=False,k=kind:self.add_calibration(k))
            input_row.addWidget(btn); self.input_buttons.append(btn)
        fl.addLayout(input_row)
        fh=QHBoxLayout(); lab=QLabel('LIGHT FRAMES · aligned and integrated'); lab.setObjectName('eyebrow'); fh.addWidget(lab); fh.addStretch()
        rm=QPushButton('Remove selected frames'); rm.setToolTip('Remove the selected frame rows from this project'); rm.clicked.connect(self.remove_selected); fh.addWidget(rm); fl.addLayout(fh)
        self.table=QTableWidget(0,5); self.table.setHorizontalHeaderLabels(['Use','Frame','Exposure','Size','Status']); self.table.horizontalHeader().setSectionResizeMode(1,QHeaderView.Stretch); self.table.verticalHeader().hide(); self.table.setSelectionBehavior(QAbstractItemView.SelectRows); self.table.setMaximumHeight(190); self.table.itemSelectionChanged.connect(self.select_frame); fl.addWidget(self.table); ll.addWidget(frames)
        split.addWidget(left)
        side=QScrollArea(); side.setWidgetResizable(True); side.setMinimumWidth(265); side.setMaximumWidth(320); side.setWidget(self._settings_panel()); split.addWidget(side); split.setSizes([900,300]); l.addWidget(split,1)
        return w

    def _settings_panel(self):
        p=QFrame(); p.setObjectName('panel'); l=QVBoxLayout(p); l.setContentsMargins(16,16,16,16); l.setSpacing(12)
        h=QLabel('Integration'); h.setStyleSheet('font-size:13pt;font-weight:650;'); l.addWidget(h)
        self._section(l,'STACK PROFILE')
        self.stack_profile=QComboBox(); self.stack_profile.addItems(['Deepsky','Widefield','Astroscape (widefield astrophoto stack with static field detection)']); self.stack_profile.currentTextChanged.connect(self.update_profile_hint); l.addWidget(self.stack_profile)
        self.profile_hint=QLabel(); self.profile_hint.setObjectName('muted'); self.profile_hint.setWordWrap(True); l.addWidget(self.profile_hint); self.update_profile_hint()
        self._section(l,'ALIGNMENT REFERENCE'); self.reference=QComboBox(); self.reference.addItem('Automatic (recommended)'); l.addWidget(self.reference)
        self._section(l,'STACKING METHOD'); self.method=QComboBox(); self.method.addItems(['Sigma clipped mean','Weighted sigma clipped mean','Median','Mean']); l.addWidget(self.method)
        self.sigma=self._spin(1,5,3,.1); self.sigma.setPrefix('Sigma  '); l.addWidget(self.sigma)
        self.method.currentTextChanged.connect(lambda value:self.sigma.setVisible('sigma clipped' in value.lower()))
        self.batch_by_filter=QCheckBox('Separate integrations by filter'); l.addWidget(self.batch_by_filter)
        group_hint=QLabel('Uses FITS FILTER metadata. Each filter becomes a separate master image.'); group_hint.setObjectName('muted'); group_hint.setWordWrap(True); l.addWidget(group_hint)
        self.method.setToolTip('Weighted mode measures star sharpness, eccentricity and signal-to-noise, then gives cleaner subframes more influence.')
        line=QFrame(); line.setFrameShape(QFrame.HLine); line.setStyleSheet('color:#2a333e'); l.addWidget(line)
        self._section(l,'CALIBRATION'); self.cal_summary=QLabel('No calibration frames'); self.cal_summary.setObjectName('muted'); self.cal_summary.setWordWrap(True); l.addWidget(self.cal_summary)
        self.auto_correct=QCheckBox('Auto-correct light frames'); self.auto_correct.setChecked(True); self.auto_correct.setToolTip('Without dark/bias/flat masters, detect and replace isolated hot/dead pixel outliers.'); l.addWidget(self.auto_correct)
        correction_hint=QLabel('Calibration frames are optional. Darks, bias and flats can still improve sensor-noise and vignetting correction.'); correction_hint.setObjectName('muted'); correction_hint.setWordWrap(True); l.addWidget(correction_hint)
        self.mask_transients=QCheckBox('Mask unusual objects'); self.mask_transients.setChecked(True); self.mask_transients.setToolTip('Builds a per-light rejection mask for one-frame bright objects and artifacts such as satellite trails, aircraft, meteors, and cosmic-ray hits. Uses four or more aligned lights; real one-frame transients can also be rejected.'); l.addWidget(self.mask_transients)
        mask_hint=QLabel('Masks are applied only during integration. They suppress changing objects while keeping the aligned star field.'); mask_hint.setObjectName('muted'); mask_hint.setWordWrap(True); l.addWidget(mask_hint)
        line=QFrame(); line.setFrameShape(QFrame.HLine); line.setStyleSheet('color:#2a333e'); l.addWidget(line)
        self.round_stars=QCheckBox('Correct elongated stars'); self.round_stars.setToolTip('Experimental correction. Inspect the result at full size; strong corrections can amplify noise.'); l.addWidget(self.round_stars)
        l.addStretch()
        return p

    def update_profile_hint(self):
        if not hasattr(self,'profile_hint'): return
        profile=self.stack_profile.currentText()
        hints={
            'Deepsky':'Star-based alignment for tracked telescope images. Uses the selected integration method.',
            'Widefield':'More permissive star matching for lens-based widefield frames.',
            'Astroscape (widefield astrophoto stack with static field detection)':'Aligns the fixed star field and rejects moving trails. The unusual-object mask can also run on other profiles.'}
        self.profile_hint.setText(hints.get(profile,'Static-field alignment with transient rejection.'))

    def _calibration_page(self):
        w=QWidget(); l=QVBoxLayout(w); l.setContentsMargins(0,0,0,0); l.setSpacing(14)
        e=QLabel('STEP 2  /  CALIBRATION'); e.setObjectName('eyebrow'); l.addWidget(e); t=QLabel('Add calibration frames'); t.setObjectName('title'); l.addWidget(t)
        text=QLabel('Calibration frames are optional. Auto-correction can replace isolated hot/dead pixel outliers. The Mask unusual objects option builds per-light rejection masks for changing bright artifacts during stacking. Darks, bias and flats still improve sensor-noise, offset and vignetting correction. Add matching calibration exposures from the Input Frames buttons on Step 1.'); text.setObjectName('muted'); text.setWordWrap(True); l.addWidget(text)
        for kind in ('Bias','Dark','Flat'):
            box=QFrame(); box.setObjectName('panel'); row=QHBoxLayout(box); row.setContentsMargins(16,12,16,12)
            col=QVBoxLayout(); name=QLabel(kind.upper()); name.setObjectName('eyebrow'); col.addWidget(name)
            details={'Bias':'Sensor offset frames (shortest exposure).','Dark':'Same exposure time and sensor temperature as lights.','Flat':'Evenly illuminated frames from the same optical setup.'}
            desc=QLabel(details[kind]); desc.setObjectName('muted'); col.addWidget(desc)
            info=QLabel('No frames added'); info.setObjectName('muted'); setattr(self,f'{kind.lower()}_label',info); col.addWidget(info); row.addLayout(col); row.addStretch()
            l.addWidget(box)
        help=QLabel('Calibration frames should match the camera, sensor mode, and image dimensions used for your lights.'); help.setObjectName('muted'); help.setWordWrap(True); l.addWidget(help)
        l.addStretch(); next_btn=QPushButton('Continue to stack →'); next_btn.clicked.connect(lambda:self.navigate(0)); l.addWidget(next_btn); return w

    def _spin(self, lo, hi, value, step, decimals=2):
        box=QDoubleSpinBox(); box.setRange(lo,hi); box.setSingleStep(step); box.setDecimals(decimals); box.setValue(value)
        return box

    def _slider(self, lo, hi, value, step, suffix="", decimals=2, preview=True):
        control=ValueSlider(lo,hi,value,step,suffix,decimals)
        if preview: control.valueChanged.connect(self.refresh_result_preview)
        return control

    def _toggle_wavelet_controls(self, enabled):
        for control_name in ("sky_denoise", "object_denoise"):
            control=getattr(self,control_name,None)
            if control is not None: control.setEnabled(bool(enabled))

    def _sync_zoom_combo(self,combo,percent):
        options=[(abs(float(combo.itemText(i).rstrip('%'))-percent),i) for i in range(1,combo.count())]
        if not options:return
        index=min(options)[1]
        combo.blockSignals(True); combo.setCurrentIndex(index); combo.blockSignals(False)

    def _develop_page(self):
        w=QWidget(); outer=QVBoxLayout(w); outer.setContentsMargins(0,0,0,0); outer.setSpacing(14)
        head=QHBoxLayout(); titles=QVBoxLayout(); eyebrow=QLabel('STEP 3  /  AFTER STACKING'); eyebrow.setObjectName('eyebrow'); titles.addWidget(eyebrow)
        title=QLabel('Edit your stacked image'); title.setObjectName('title'); titles.addWidget(title)
        desc=QLabel('Your stack opens here automatically. Adjust it, or open a previously stacked image to edit.'); desc.setObjectName('muted'); titles.addWidget(desc); head.addLayout(titles); head.addStretch()
        self.result_group=QComboBox(); self.result_group.setToolTip('Choose which filter integration to develop'); self.result_group.currentIndexChanged.connect(self.select_result_group); self.result_group.hide(); head.addWidget(self.result_group,0,Qt.AlignVCenter)
        self.identify_btn=QPushButton('Identify objects'); self.identify_btn.setToolTip('Plate-solve a reduced preview with Astrometry.net and label catalogued objects. Requires your API key and internet access.'); self.identify_btn.clicked.connect(self.identify_objects); head.addWidget(self.identify_btn,0,Qt.AlignVCenter)
        self.open_stack_btn=QPushButton('Open stacked image to edit'); self.open_stack_btn.clicked.connect(self.open_existing); head.addWidget(self.open_stack_btn,0,Qt.AlignVCenter); outer.addLayout(head)
        split=QSplitter(Qt.Horizontal); split.setChildrenCollapsible(False)
        view_panel=QFrame(); view_panel.setObjectName('panel'); vl=QVBoxLayout(view_panel); vl.setContentsMargins(12,12,12,12)
        viewbar=QHBoxLayout(); self.develop_label=QLabel('No stacked image yet'); self.develop_label.setObjectName('muted'); viewbar.addWidget(self.develop_label); viewbar.addStretch()
        self.clear_labels_btn=QPushButton('Clear object labels'); self.clear_labels_btn.setVisible(False); self.clear_labels_btn.clicked.connect(self.clear_object_labels); viewbar.addWidget(self.clear_labels_btn)
        self.develop_zoom=QComboBox(); self.develop_zoom.addItems(['Fit','25%','50%','75%','100%','125%','150%','200%','300%','400%','600%','800%']); self.develop_zoom.setToolTip('Mouse wheel or pinch zooms around the pointer. Drag to pan.'); viewbar.addWidget(self.develop_zoom); vl.addLayout(viewbar)
        self.develop_image=ImageView(); self.develop_image.setAcceptDrops(False); self.develop_zoom.currentTextChanged.connect(self.develop_image.set_zoom); self.develop_image.zoomChanged.connect(lambda value:self._sync_zoom_combo(self.develop_zoom,value)); vl.addWidget(self.develop_image,1); split.addWidget(view_panel)
        editor=QFrame(); editor.setObjectName('panel'); el=QVBoxLayout(editor); el.setContentsMargins(12,12,12,12)
        self.edit_tabs=QTabWidget(); el.addWidget(self.edit_tabs,1)

        basic=QWidget(); bl=QVBoxLayout(basic); bl.setSpacing(8)
        self.auto_stretch=QCheckBox('Auto stretch'); self.auto_stretch.setChecked(True); self.auto_stretch.toggled.connect(self.refresh_result_preview); bl.addWidget(self.auto_stretch)
        form=QFormLayout(); form.setVerticalSpacing(10)
        self.stretch_strength=self._slider(1,30,10,1,decimals=0); form.addRow('Stretch strength',self.stretch_strength)
        self.black_point=self._slider(0,10,.5,.1); form.addRow('Black point',self.black_point)
        self.exposure=self._slider(-5,5,0,.1,suffix=' EV'); form.addRow('Exposure',self.exposure)
        self.contrast=self._slider(.5,2,1,.05); form.addRow('Contrast',self.contrast)
        self.gamma=self._slider(.4,2.5,1,.05); form.addRow('Midtone gamma',self.gamma)
        bl.addLayout(form); bl.addStretch(); self.edit_tabs.addTab(basic,'Tone')

        color=QWidget(); cl=QVBoxLayout(color); cl.setSpacing(8)
        self.color_enhance=QCheckBox('Auto color enhancement'); self.color_enhance.setChecked(True); self.color_enhance.toggled.connect(self.refresh_result_preview); cl.addWidget(self.color_enhance)
        self.neutralize=QCheckBox('Neutralize sky background'); self.neutralize.toggled.connect(self.refresh_result_preview); cl.addWidget(self.neutralize)
        cf=QFormLayout(); self.saturation=self._slider(0,2,1,.05); cf.addRow('Saturation',self.saturation)
        self.vibrance=self._slider(0,1,0,.05); cf.addRow('Vibrance',self.vibrance)
        self.red=self._slider(.5,1.5,1,.01); cf.addRow('Red balance',self.red)
        self.green=self._slider(.5,1.5,1,.01); cf.addRow('Green balance',self.green)
        self.blue=self._slider(.5,1.5,1,.01); cf.addRow('Blue balance',self.blue)
        self.red_sat=self._slider(0,2,1,.05); cf.addRow('Red / H-alpha',self.red_sat)
        self.green_sat=self._slider(0,2,1,.05); cf.addRow('Green enhancement',self.green_sat)
        self.blue_sat=self._slider(0,2,1,.05); cf.addRow('Blue enhancement',self.blue_sat)
        self.object_enhance=self._slider(0,1,0,.05); self.object_enhance.setToolTip('Enhances diffuse object color and local structure while reducing changes to point stars. Plate-solved galaxy and nebula positions guide its mask. This runs locally and does not require an AI model or network access.')
        cf.addRow('Adaptive object color & structure',self.object_enhance)
        enhance_note=QLabel('Signal-aware local enhancement. Plate-solved galaxies and nebulae can guide its mask; point stars are protected. Runs on your computer.'); enhance_note.setObjectName('muted'); enhance_note.setWordWrap(True); cl.addWidget(enhance_note)
        cl.addLayout(cf); cl.addStretch(); self.edit_tabs.addTab(color,'Color')

        detail=QWidget(); dl=QVBoxLayout(detail); dl.setSpacing(8)
        self.auto_denoise=QCheckBox('Enable sky/object denoise'); self.auto_denoise.toggled.connect(self.refresh_result_preview); dl.addWidget(self.auto_denoise)
        self.auto_denoise.toggled.connect(self._toggle_wavelet_controls)
        df=QFormLayout(); self.sky_denoise=self._slider(0,1,.7,.05); df.addRow('Sky noise reduction',self.sky_denoise)
        self.object_denoise=self._slider(0,1,.5,.05); df.addRow('Nebula / object noise reduction',self.object_denoise)
        self.color_denoise=self._slider(0,1,.65,.05); self.color_denoise.setToolTip('Reduces red, green and blue speckles independently of the Denoise checkbox while preserving luminance detail.')
        df.addRow('Color noise reduction',self.color_denoise)
        self.sharpen=QCheckBox('Sharpen detail'); self.sharpen.toggled.connect(self.refresh_result_preview); df.addRow(self.sharpen)
        self.sharpen_amount=self._slider(0,2,.5,.05); df.addRow('Sharpen amount',self.sharpen_amount)
        self._toggle_wavelet_controls(self.auto_denoise.isChecked())
        dl.addLayout(df); note=QLabel('Color noise reduction works independently. Denoise enables the sky and object sliders. Compare at 100% zoom; strong denoising can soften faint detail.'); note.setObjectName('muted'); note.setWordWrap(True); dl.addWidget(note)

        star_box=QFrame(); star_box.setObjectName('panel'); sl=QVBoxLayout(star_box); sl.setContentsMargins(10,10,10,10)
        star_title=QLabel('STAR REMOVAL'); star_title.setObjectName('eyebrow'); sl.addWidget(star_title)
        self.star_reach=self._slider(.5,2.5,1,.1,decimals=1,preview=False); sf=QFormLayout(); sf.addRow('Mask reach',self.star_reach); sl.addLayout(sf)
        self.remove_stars_btn=QPushButton('Create starless image'); self.remove_stars_btn.setMinimumHeight(38); self.remove_stars_btn.setToolTip('Remove stars and create a starless background layer.'); self.remove_stars_btn.clicked.connect(self.start_star_removal); sl.addWidget(self.remove_stars_btn)
        self.starnet_btn=QPushButton('AI star removal · StarNet2'); self.starnet_btn.setMinimumHeight(38); self.starnet_btn.setToolTip('Uses the separately installed StarNet2 command-line tool when available.'); self.starnet_btn.clicked.connect(self.start_starnet_removal); sl.addWidget(self.starnet_btn)
        self.restore_stars_btn=QPushButton('Restore rectified stars'); self.restore_stars_btn.setMinimumHeight(38); self.restore_stars_btn.setToolTip('Add the rectified star layer back over the starless image.'); self.restore_stars_btn.setEnabled(False); self.restore_stars_btn.clicked.connect(self.restore_rectified_stars); sl.addWidget(self.restore_stars_btn)
        self.graxpert_strength=self._slider(0,1,.55,.05,preview=False); gf=QFormLayout(); gf.addRow('GraXpert AI denoise',self.graxpert_strength); sl.addLayout(gf)
        self.graxpert_gpu=QCheckBox('Use GPU acceleration (experimental)'); self.graxpert_gpu.setChecked(False)
        self.graxpert_gpu.setToolTip('Off uses CPU processing. GPU acceleration may be faster, but some graphics drivers can time out during AI denoising. GPU mode uses a smaller batch to reduce memory use.')
        sl.addWidget(self.graxpert_gpu)
        graxpert_note=QLabel('CPU mode is the safer default. It can take much longer on large images.'); graxpert_note.setObjectName('muted'); graxpert_note.setWordWrap(True); sl.addWidget(graxpert_note)
        self.graxpert_btn=QPushButton('AI denoise starless image'); self.graxpert_btn.setMinimumHeight(38); self.graxpert_btn.setToolTip('Runs the bundled GraXpert AI denoiser on the current starless image.'); self.graxpert_btn.setEnabled(False); self.graxpert_btn.clicked.connect(self.start_graxpert_denoise); sl.addWidget(self.graxpert_btn)
        self.save_starless_btn=QPushButton('Save starless layer · FITS32 / TIFF32'); self.save_starless_btn.setMinimumHeight(38); self.save_starless_btn.setEnabled(False); self.save_starless_btn.clicked.connect(self.save_starless_layer); sl.addWidget(self.save_starless_btn)
        self.save_star_layer_btn=QPushButton('Save rectified stars · TIFF32 RGBA'); self.save_star_layer_btn.setMinimumHeight(38); self.save_star_layer_btn.setEnabled(False); self.save_star_layer_btn.clicked.connect(self.save_rectified_star_layer); sl.addWidget(self.save_star_layer_btn)
        self.combine_layers_btn=QPushButton('Combine externally edited layers'); self.combine_layers_btn.setMinimumHeight(38); self.combine_layers_btn.clicked.connect(self.combine_external_layers); sl.addWidget(self.combine_layers_btn)
        star_note=QLabel('Native star removal reconstructs the covered background; StarNet2 AI is available as an optional separate tool. GraXpert AI denoises the starless result. Save both layers as 32-bit files, edit them externally, then combine the edited background with its transparent RGBA star layer.'); star_note.setObjectName('muted'); star_note.setWordWrap(True); sl.addWidget(star_note)
        dl.addWidget(star_box); dl.addStretch()
        detail_scroll=QScrollArea(); detail_scroll.setWidgetResizable(True); detail_scroll.setFrameShape(QFrame.NoFrame); detail_scroll.setWidget(detail); self.edit_tabs.addTab(detail_scroll,'Detail')

        background=QWidget(); gl=QVBoxLayout(background); gl.setSpacing(8)
        self.auto_dark=QCheckBox('Set black point automatically'); self.auto_dark.toggled.connect(self.refresh_result_preview); gl.addWidget(self.auto_dark)
        self.remove_gradient=QCheckBox('Remove broad background gradient'); self.remove_gradient.toggled.connect(self.refresh_result_preview); gl.addWidget(self.remove_gradient)
        note=QLabel('Gradient removal can also remove broad nebula structure. Compare with it off before exporting.'); note.setObjectName('muted'); note.setWordWrap(True); gl.addWidget(note); gl.addStretch(); self.edit_tabs.addTab(background,'Background')
        reset=QPushButton('Reset edits'); reset.clicked.connect(self.reset_edits); el.addWidget(reset)
        split.addWidget(editor); split.setSizes([850,350]); outer.addWidget(split,1)
        return w

    def _export_page(self):
        w=QWidget(); l=QVBoxLayout(w); l.setContentsMargins(0,0,0,0); l.setSpacing(16)
        eyebrow=QLabel('STEP 4  /  EXPORT'); eyebrow.setObjectName('eyebrow'); l.addWidget(eyebrow)
        title=QLabel('Save your image'); title.setObjectName('title'); l.addWidget(title)
        note=QLabel('FITS keeps the original linear stack for later scientific processing. TIFF saves the developed preview with your selected edits.'); note.setObjectName('muted'); note.setWordWrap(True); l.addWidget(note)
        panel=QFrame(); panel.setObjectName('panel'); pl=QVBoxLayout(panel); pl.setContentsMargins(20,18,20,18)
        label=QLabel('FILE FORMAT'); label.setObjectName('eyebrow'); pl.addWidget(label)
        self.output_format=QComboBox(); self.output_format.addItems(['FITS · 32-bit linear','FITS · 16-bit linear scaled','TIFF · 8-bit developed','TIFF · 16-bit developed','TIFF · 32-bit linear','JPEG · 8-bit developed']); self.output_format.currentIndexChanged.connect(self.update_export_hint); pl.addWidget(self.output_format)
        self.export_hint=QLabel(); self.export_hint.setObjectName('muted'); self.export_hint.setWordWrap(True); pl.addWidget(self.export_hint)
        self.page_export_btn=QPushButton('Choose location and export'); self.page_export_btn.setObjectName('primary'); self.page_export_btn.clicked.connect(self.export); pl.addWidget(self.page_export_btn)
        l.addWidget(panel); l.addStretch(); self.update_export_hint(); return w

    def update_export_hint(self):
        if not hasattr(self,'export_hint'): return
        index=self.output_format.currentIndex()
        if index in (0,1,4):
            detail=' Export the selected filter master individually.' if self.result_group.isVisible() else ''
            descriptions={0:'FITS 32-bit stores the original floating point linear data.',1:'FITS 16-bit linearly scales values into the 16-bit range and records the source range in the header.',4:'TIFF 32-bit stores the linear floating point master.'}
            self.export_hint.setText(descriptions[index]+' Starless edits are included when active.'+detail)
        else:
            detail=' Export the selected filter master individually.' if self.result_group.isVisible() else ''
            self.export_hint.setText('This format saves the developed rendering with current stretch, color, background and detail edits.'+detail)

    def edit_options(self):
        return {"stretch_strength":self.stretch_strength.value(),"black_point":self.black_point.value(),
                "exposure":self.exposure.value(),"contrast":self.contrast.value(),"gamma":self.gamma.value(),
                "saturation":self.saturation.value(),"vibrance":self.vibrance.value(),
                "red":self.red.value(),"green":self.green.value(),"blue":self.blue.value(),
                "red_saturation":self.red_sat.value(),"green_saturation":self.green_sat.value(),"blue_saturation":self.blue_sat.value(),
                "sky_denoise":self.sky_denoise.value(),"object_denoise":self.object_denoise.value(),"sharpen":self.sharpen.isChecked(),
                "color_denoise":self.color_denoise.value(),
                "sharpen_amount":self.sharpen_amount.value(),"object_enhance":self.object_enhance.value(),
                "object_regions":list(self.astrometry_annotations),"remove_gradient":self.remove_gradient.isChecked(),
                "neutralize":self.neutralize.isChecked()}

    def reset_edits(self):
        self.auto_stretch.setChecked(True); self.auto_dark.setChecked(False); self.color_enhance.setChecked(True)
        self.auto_denoise.setChecked(False); self.neutralize.setChecked(False); self.sharpen.setChecked(False); self.remove_gradient.setChecked(False)
        self.stretch_strength.setValue(10); self.black_point.setValue(.5); self.exposure.setValue(0); self.contrast.setValue(1); self.gamma.setValue(1)
        self.saturation.setValue(1); self.vibrance.setValue(0); self.red.setValue(1); self.green.setValue(1); self.blue.setValue(1)
        self.red_sat.setValue(1); self.green_sat.setValue(1); self.blue_sat.setValue(1)
        self.object_enhance.setValue(0); self.sky_denoise.setValue(.7); self.object_denoise.setValue(.5); self.color_denoise.setValue(.65); self.sharpen_amount.setValue(.5)

    def _section(self,l,text):
        x=QLabel(text); x.setObjectName('eyebrow'); l.addWidget(x)

    def navigate(self,i):
        self.pages.setCurrentIndex(i)
        for j,b in enumerate(self.nav): b.setChecked(j==i)

    def add_lights(self):
        paths,_=QFileDialog.getOpenFileNames(self,'Add light frames','','Light frames: FITS, camera RAW, JPEG (*.fit *.fits *.fts *.3fr *.ari *.arw *.bay *.cap *.cr2 *.cr3 *.crw *.dcs *.dcr *.dng *.drf *.eip *.erf *.fff *.gpr *.iiq *.k25 *.kdc *.mdc *.mef *.mos *.mrw *.nef *.nrw *.obm *.orf *.pef *.ptx *.pxn *.r3d *.raf *.raw *.rwl *.rw2 *.rwz *.sr2 *.srf *.srw *.x3f *.jpg *.jpeg);;All files (*.*)')
        self.add_paths(paths)
    def open_existing(self):
        allowed=FIT_EXTENSIONS|JPEG_EXTENSIONS|IMAGE_EXTENSIONS
        patterns=' '.join('*'+ext for ext in sorted(allowed))
        path,_=QFileDialog.getOpenFileName(self,'Open an existing stacked image','',f'Images ({patterns});;All files (*.*)')
        if not path:return
        self.open_btn.setEnabled(False); self.open_stack_btn.setEnabled(False); self.status.setText('●  Loading image…')
        self.load_worker=ImageLoadWorker(path); self.load_worker.loaded.connect(self.on_existing_loaded); self.load_worker.failed.connect(self.on_existing_failed); self.load_worker.start()
    def on_existing_loaded(self,data,header,path):
        self.group_results={}; self.result_group.blockSignals(True); self.result_group.clear(); self.result_group.hide(); self.result_group.blockSignals(False)
        self.clear_object_labels()
        self._clear_star_layers(); self.output,self.output_header=data,header; self.original_output=data; self.original_header=header; self.starless_mode=False; self.result_visible=True; self.viewlabel.setText(Path(path).name); self.develop_label.setText('Opened image · '+Path(path).name)
        self.open_btn.setEnabled(True); self.open_stack_btn.setEnabled(True); self.status.setText('●  Image opened for editing'); self.refresh_result_preview(); self.navigate(2)
    def on_existing_failed(self,error):
        self.open_btn.setEnabled(True); self.open_stack_btn.setEnabled(True); self.status.setText('●  Could not open image'); QMessageBox.critical(self,'Could not open image',error)
    def identify_objects(self):
        if self.output is None or not self.result_visible:
            QMessageBox.information(self,'No stacked image','Run integration or open an existing image before identifying objects.')
            return
        if self.astrometry_worker is not None and self.astrometry_worker.isRunning():
            return
        consent=QMessageBox.question(self,'Send reduced preview to Astrometry.net',
            'Object names require an Astrometry.net plate solve. AstroStack will upload a reduced JPEG preview (up to about 900 pixels wide), rendered with your current edits. It will request non-public visibility. The full-resolution source image is not uploaded. Astrometry.net will process the preview on its service. Continue?',
            QMessageBox.Yes|QMessageBox.No,QMessageBox.No)
        if consent!=QMessageBox.Yes:
            return
        key,ok=QInputDialog.getText(self,'Astrometry.net API key',
            'Enter your Astrometry.net API key. It is used for this solve only and is not saved.',QLineEdit.Password)
        if not ok or not key.strip():
            return
        settings={"auto_stretch":self.auto_stretch.isChecked(),"color_enhance":self.color_enhance.isChecked(),
                  "auto_dark":self.auto_dark.isChecked(),"denoise":self.auto_denoise.isChecked(),"options":self.edit_options()}
        self.identify_btn.setEnabled(False); self.status.setText('●  Preparing object identification…')
        self.astrometry_worker=AstrometryWorker(self.output,settings,key.strip())
        self.astrometry_worker.progress.connect(self.on_astrometry_progress)
        self.astrometry_worker.solved.connect(self.on_astrometry_solved)
        self.astrometry_worker.failed.connect(self.on_astrometry_failed)
        self.astrometry_worker.finished.connect(lambda:self.identify_btn.setEnabled(True))
        self.astrometry_worker.start()
    def on_astrometry_progress(self,message):
        self.status.setText('●  '+message)
    def on_astrometry_solved(self,annotations,calibration):
        self.astrometry_annotations=list(annotations)
        self.image.set_overlays(self.astrometry_annotations); self.develop_image.set_overlays(self.astrometry_annotations)
        self.clear_labels_btn.setVisible(bool(self.astrometry_annotations))
        center=''
        try: center=f" · RA {float(calibration['ra']):.4f}° / Dec {float(calibration['dec']):.4f}°"
        except (KeyError,TypeError,ValueError): pass
        if not annotations:
            self.status.setText('●  Plate solved; no catalogued object labels found'+center)
            QMessageBox.information(self,'Plate solve complete','Astrometry.net solved the field, but returned no catalogued objects with label positions.'+center)
            return
        names='\n'.join(f"• {item['name']}" for item in annotations[:40])
        extra=f"\n…and {len(annotations)-40} more" if len(annotations)>40 else ''
        self.status.setText(f'●  Identified {len(annotations)} catalogued objects'+center)
        if self.object_enhance.value()>0:
            self.refresh_result_preview()
        QMessageBox.information(self,'Objects identified',f"Found {len(annotations)} catalogued object(s). Labels are overlaid on the image.{center}\n\n{names}{extra}")
    def on_astrometry_failed(self,error):
        self.status.setText('●  Object identification failed')
        QMessageBox.critical(self,'Object identification failed',error)
    def clear_object_labels(self):
        self.astrometry_annotations=[]
        if hasattr(self,'image'): self.image.set_overlays([])
        if hasattr(self,'develop_image'): self.develop_image.set_overlays([])
        if hasattr(self,'clear_labels_btn'): self.clear_labels_btn.setVisible(False)
        if hasattr(self,'object_enhance') and self.object_enhance.value()>0:
            self.refresh_result_preview()
    def add_paths(self,paths):
        existing={f.path for f in self.frames if f.kind=='Light'}
        for p in paths:
            if Path(p).suffix.lower() not in (FIT_EXTENSIONS | RAW_EXTENSIONS | JPEG_EXTENSIONS) or p in existing: continue
            self.frames.append(Frame(p)); existing.add(p)
        self.refresh_table()
        if self.frames and self.image._arr is None:
            self.table.setCurrentCell(0,1)
    def add_calibration(self,kind):
        paths,_=QFileDialog.getOpenFileNames(self,f'Add {kind.lower()} frames','','Calibration frames: FITS or camera RAW (*.fit *.fits *.fts *.3fr *.ari *.arw *.bay *.cap *.cr2 *.cr3 *.crw *.dcs *.dcr *.dng *.drf *.eip *.erf *.fff *.gpr *.iiq *.k25 *.kdc *.mdc *.mef *.mos *.mrw *.nef *.nrw *.obm *.orf *.pef *.ptx *.pxn *.r3d *.raf *.raw *.rwl *.rw2 *.rwz *.sr2 *.srf *.srw *.x3f);;All files (*.*)')
        found={f.path for group in self.calibrations.values() for f in group}
        for p in paths:
            if Path(p).suffix.lower() in (FIT_EXTENSIONS | RAW_EXTENSIONS) and p not in found: self.calibrations[kind].append(Frame(p,kind))
        self.refresh_calibration()
    def refresh_calibration(self):
        for k,g in self.calibrations.items(): getattr(self,f'{k.lower()}_label').setText(f'{len(g)} frame(s)')
        total=sum(map(len,self.calibrations.values())); self.cal_summary.setText(f'{total} calibration frame(s) · Bias {len(self.calibrations["Bias"])} · Dark {len(self.calibrations["Dark"])} · Flat {len(self.calibrations["Flat"])}' if total else 'No calibration frames')
    def refresh_table(self):
        self.table.setRowCount(len(self.frames)); self.reference.clear(); self.reference.addItem('Best quality (automatic)')
        for i,f in enumerate(self.frames):
            check=QTableWidgetItem(); check.setFlags(Qt.ItemIsUserCheckable|Qt.ItemIsEnabled|Qt.ItemIsSelectable); check.setCheckState(Qt.Checked if f.enabled else Qt.Unchecked); self.table.setItem(i,0,check)
            self.table.setItem(i,1,QTableWidgetItem(Path(f.path).name));
            if f.data is not None: self._fill_frame_row(i,f,"")
            else:
                self.table.setItem(i,2,QTableWidgetItem('…')); self.table.setItem(i,3,QTableWidgetItem('Reading')); self.table.setItem(i,4,QTableWidgetItem('Loading'))
            self.reference.addItem(Path(f.path).name)
        self.count.setText(f'{len(self.frames)} light frame(s)')
        pending=[f for f in self.frames if f.data is None and f.path not in self._frames_loading]
        if pending:
            self._frames_loading.update(f.path for f in pending); self.run_btn.setEnabled(False); self.status.setText('●  Loading frame metadata…')
            worker=FrameScanWorker(pending); worker.frame_loaded.connect(self.on_frame_loaded); worker.progress.connect(self.on_scan_progress); worker.finished.connect(self.on_scan_finished)
            self._scan_workers.append(worker); worker.start()
    def _fill_frame_row(self,row,frame,error):
        if error:
            self.table.setItem(row,2,QTableWidgetItem('—')); self.table.setItem(row,3,QTableWidgetItem('Read error')); self.table.setItem(row,4,QTableWidgetItem('Error'))
            if self.table.item(row,1): self.table.item(row,1).setToolTip(error)
            return
        shape=frame.shape or (frame.data.shape if frame.data is not None else (0,0)); exp=(frame.header or {}).get('EXPTIME','—')
        self.table.setItem(row,2,QTableWidgetItem(f'{exp} s' if exp not in ('—',0) else '—'))
        self.table.setItem(row,3,QTableWidgetItem(f'{shape[-1]} × {shape[-2]}'))
        self.table.setItem(row,4,QTableWidgetItem('Ready'))
    def on_frame_loaded(self,frame,error,preview):
        self._frames_loading.discard(frame.path)
        if preview is not None: self._frame_previews[frame.path]=preview
        row=next((i for i,item in enumerate(self.frames) if item is frame),None)
        if row is not None:
            self._fill_frame_row(row,frame,error)
            if self.table.currentRow()==row and not error: self.preview_frame(row)
    def on_scan_finished(self):
        self._scan_workers=[w for w in self._scan_workers if w.isRunning()]
        if not self._frames_loading:
            self.run_btn.setEnabled(True); self.status.setText('●  Frames ready')
    def on_scan_progress(self,current,total):
        self.status.setText(f'●  Reading frame previews · {current}/{total}')
    def select_frame(self):
        row=self.table.currentRow()
        if row>=0: self.preview_frame(row)
    def preview_frame(self,row):
        if not 0<=row<len(self.frames): return
        try:
            data=self.frames[row].data
            if data is None:
                data=self._frame_previews.get(self.frames[row].path)
                if data is None:
                    self.image.clear(); self.image.setText('Preview unavailable'); return
            preview=preview_sized(data); self.image.set_image(preview); self.viewlabel.setText(Path(self.frames[row].path).name)
            if self.output is None: self.develop_image.set_image(preview); self.develop_label.setText('Preview · '+Path(self.frames[row].path).name)
        except Exception as ex: QMessageBox.warning(self,'Could not open image',str(ex))
    def remove_selected(self):
        rows=sorted({i.row() for i in self.table.selectedIndexes()},reverse=True)
        for i in rows: self.frames.pop(i)
        self.refresh_table()
    def run_stack(self):
        if not self.run_btn.isEnabled(): return
        for i in range(self.table.rowCount()): self.frames[i].enabled=self.table.item(i,0).checkState()==Qt.Checked
        enabled=[f for f in self.frames if f.kind=='Light' and f.enabled]
        if not enabled: QMessageBox.information(self,'No light frames','Add or enable at least one light frame first.'); return
        self.run_btn.setEnabled(False)
        for button in self.input_buttons: button.setEnabled(False)
        self.progress.setValue(0); self.proglabel.setText('Starting integration'); self.status.setText('●  Processing'); self.status.setStyleSheet('color:#f0c36c;font-weight:600;')
        self._live_preview_limits=None
        calibration=tuple(self.calibrations[k] for k in ('Bias','Dark','Flat'))
        profile=self.stack_profile.currentText(); auto_correct=self.auto_correct.isChecked(); mask_transients=self.mask_transients.isChecked()
        if self.batch_by_filter.isChecked():
            self.worker=BatchWorker(self.frames,self.method.currentText(),self.sigma.value(),calibration,self.round_stars.isChecked(),profile,auto_correct,mask_transients)
            self.worker.done.connect(self.on_batch_done)
        else:
            self.worker=Worker(self.frames,self.reference.currentIndex()-1,self.method.currentText(),self.sigma.value(),calibration,self.round_stars.isChecked(),profile,auto_correct,mask_transients)
            self.worker.done.connect(self.on_done)
        self.worker.progress.connect(self.on_progress); self.worker.preview.connect(self.on_stack_preview); self.worker.failed.connect(self.on_failed); self.worker.start()
    def _set_inputs_enabled(self,enabled):
        for button in self.input_buttons: button.setEnabled(enabled)
    def on_progress(self,v,s): self.progress.setValue(v); self.proglabel.setText(s)
    def on_stack_preview(self,image,count,group):
        total=sum(1 for frame in self.frames if frame.enabled and frame.kind=='Light'
                  and (not group or str((frame.header or {}).get('FILTER') or (frame.header or {}).get('FILTERID') or 'Unfiltered').strip()==group))
        label=f'{self.stack_profile.currentText()} · Live stack {count}/{total} frames'
        if group: label=f'{group} · {label}'
        data=np.asarray(display_plane(image),dtype=np.float32)
        finite=data[np.isfinite(data)]
        if not finite.size:return
        if self._live_preview_limits is None:
            low,high=np.percentile(finite,[0.1,99.95])
            if high<=low: high=low+1
            self._live_preview_limits=(float(low),float(high))
        low,high=self._live_preview_limits
        shown=np.clip((np.nan_to_num(data,nan=low)-low)/(high-low),0,1)
        shown=np.arcsinh(shown*10)/np.arcsinh(10)
        rendered=np.uint8(np.clip(shown*255,0,255))
        self.viewlabel.setText(label); self.image.set_image(rendered,rendered=True)
        self.develop_label.setText(label); self.develop_image.set_image(rendered,rendered=True)
    def on_done(self,data,count,errors,header):
        self.group_results={}; self.result_group.blockSignals(True); self.result_group.clear(); self.result_group.hide(); self.result_group.blockSignals(False)
        self.clear_object_labels()
        self._clear_star_layers(); self.output,self.output_header=data,header; self.original_output=data; self.original_header=header; self.starless_mode=False; self.result_visible=True; self.viewlabel.setText(f'Integrated result · {count} frames'); self.image.set_image(preview_sized(data)); self._set_inputs_enabled(True); self.run_btn.setEnabled(True); self.progress.setValue(100); self.proglabel.setText('Integration complete'); self.status.setText('●  Integration complete'); self.status.setStyleSheet('color:#71d8bc;font-weight:600;'); self.refresh_result_preview(); self.navigate(2)
        if errors: QMessageBox.information(self,'Integration notes',f'{count} frames integrated. Some frames may have been skipped; other notes describe applied processing.\n\n'+'\n'.join(errors[:12]))
    def on_batch_done(self,payload):
        self.group_results=payload['groups']; names=list(self.group_results)
        self.result_group.blockSignals(True); self.result_group.clear(); self.result_group.addItems(names); self.result_group.setVisible(len(names)>1); self.result_group.blockSignals(False)
        self._set_inputs_enabled(True); self.run_btn.setEnabled(True); self.result_visible=True
        self.select_result_group(0); self.progress.setValue(100); self.proglabel.setText('Integration complete'); self.status.setText(f'●  Batch integration complete · {len(names)} filter group(s)'); self.status.setStyleSheet('color:#71d8bc;font-weight:600;'); self.navigate(2)
        errors=payload.get('errors',[])
        if errors: QMessageBox.information(self,'Batch integration notes','Some groups or frames produced notes:\n\n'+'\n'.join(errors[:16]))
    def select_result_group(self,index):
        if not self.group_results or not 0<=index<len(self.group_results):return
        self.clear_object_labels()
        name=self.result_group.itemText(index)
        data,count,errors,header=self.group_results[name]
        self.output,self.output_header=data,header; self.original_output=data; self.original_header=header
        self._clear_star_layers(); self.starless_mode=False; self.result_visible=True
        self.viewlabel.setText(f'{name} · {count} frames'); self.image.set_image(preview_sized(data)); self.refresh_result_preview()
    def on_failed(self,msg):
        self._set_inputs_enabled(True); self.run_btn.setEnabled(True); self.proglabel.setText('Integration stopped'); self.status.setText('●  Processing error'); self.status.setStyleSheet('color:#ff8a80;font-weight:600;'); QMessageBox.critical(self,'Integration failed',msg)
    def start_star_removal(self):
        if self.original_output is None:
            QMessageBox.information(self,'Stack an image first','Run integration or open an existing image before removing stars.'); return
        if getattr(self,'star_worker',None) and self.star_worker.isRunning(): return
        self._set_star_jobs_enabled(False); self.status.setText('●  Detecting stars and reconstructing the background…')
        self.star_worker=StarRemovalWorker(self.original_output,self.star_reach.value())
        self.star_worker.removed.connect(self.on_star_removal_done); self.star_worker.failed.connect(self.on_star_removal_failed); self.star_worker.start()
    def _find_starnet_cli(self):
        candidates=[Path('C:/Program Files/StarNet2/bin/starnet2.exe'),Path('C:/Program Files/StarNet2/bin/StarNet2.exe'),
                    Path.home()/'AppData/Local/Programs/StarNet2/bin/starnet2.exe']
        for folder in (Path('C:/Program Files/StarNet2/bin'),Path.home()/'AppData/Local/Programs/StarNet2/bin'):
            if folder.is_dir(): candidates.extend(folder.glob('*.exe'))
        return next((str(path) for path in candidates if path.is_file()),'')
    def _find_graxpert_cli(self):
        app_dir=Path(sys.executable).resolve().parent if getattr(sys,'frozen',False) else Path(__file__).resolve().parent
        candidates=[app_dir/'AI_Tools'/'GraXpert'/'GraXpert.exe',
                    Path.home()/'AppData/Local/Programs/GraXpert/GraXpert.exe',Path('C:/Program Files/GraXpert/GraXpert.exe')]
        return next((str(path) for path in candidates if path.is_file()),'')
    def _set_star_jobs_enabled(self,enabled):
        self.remove_stars_btn.setEnabled(enabled)
        self.starnet_btn.setEnabled(enabled)
        self.graxpert_btn.setEnabled(enabled and self.starless_output is not None)
    def _clear_star_layers(self):
        self.starless_output=None; self.rectified_star_output=None; self.star_mask_output=None
        self.restore_stars_btn.setEnabled(False); self.save_starless_btn.setEnabled(False); self.save_star_layer_btn.setEnabled(False); self.graxpert_btn.setEnabled(False)
    def start_starnet_removal(self):
        if self.original_output is None:
            QMessageBox.information(self,'Stack an image first','Run integration or open an existing image before AI star removal.'); return
        if getattr(self,'starnet_worker',None) and self.starnet_worker.isRunning(): return
        executable=self._find_starnet_cli()
        if not executable:
            dialog=QMessageBox(self); dialog.setWindowTitle('StarNet2 CLI not found')
            dialog.setText('StarNet2 is a separate AI tool and is not redistributed in this package.')
            dialog.setInformativeText('Download it from the official site and accept its license during setup. After installation AstroStack will detect it automatically. If you already have the portable CLI, locate its executable instead.')
            download=dialog.addButton('Open official download',QMessageBox.ButtonRole.ActionRole)
            locate=dialog.addButton('Locate existing CLI',QMessageBox.ButtonRole.ActionRole)
            dialog.addButton(QMessageBox.StandardButton.Cancel); dialog.exec()
            if dialog.clickedButton() is download:
                QDesktopServices.openUrl(QUrl('https://starnetastro.com/cli-tools/starnet/')); return
            if dialog.clickedButton() is not locate:return
            executable,_=QFileDialog.getOpenFileName(self,'Select the StarNet2 command-line executable','','StarNet2 executable (starnet2.exe);;Executables (*.exe)')
            if not executable:return
        self._set_star_jobs_enabled(False); self.status.setText('●  StarNet2 AI is separating stars…')
        self.starnet_worker=StarNetWorker(self.original_output,executable)
        self.starnet_worker.removed.connect(self.on_starnet_done); self.starnet_worker.failed.connect(self.on_star_removal_failed); self.starnet_worker.start()
    def on_starnet_done(self,data,rectified,mask,note):
        count=int(np.count_nonzero(np.asarray(mask)>0.1))
        self.on_star_removal_done(data,rectified,mask,count,'StarNet2 AI · '+(note or 'elongated-star correction applied when possible'))
    def on_star_removal_done(self,data,rectified,mask,count,correction_note):
        if count==0:
            self._set_star_jobs_enabled(True); QMessageBox.information(self,'No stars detected','No stars were detected at the current settings. Try StarNet2 AI or increase Mask reach.'); return
        self.clear_object_labels(); self.starless_output=np.asarray(data,dtype=np.float32); self.rectified_star_output=np.asarray(rectified,dtype=np.float32)
        self.star_mask_output=np.clip(np.asarray(mask,dtype=np.float32),0,1)
        self.output=data; self.output_header=self.original_header; self.starless_mode=True
        self._set_star_jobs_enabled(True); self.restore_stars_btn.setEnabled(True); self.save_starless_btn.setEnabled(True); self.save_star_layer_btn.setEnabled(True)
        summary=f'Starless image ready · {correction_note}' if str(correction_note).startswith('StarNet2 AI') else f'Starless image ready · {count} sources · {correction_note}'
        self.status.setText('●  '+summary); self.refresh_result_preview()
    def on_star_removal_failed(self,error):
        self._set_star_jobs_enabled(True); self.status.setText('●  Star removal failed'); QMessageBox.critical(self,'Star removal failed',error)
    def restore_rectified_stars(self):
        if getattr(self,'rectified_star_output',None) is None:return
        self.output=self.rectified_star_output; self.output_header=self.original_header; self.starless_mode=False
        self.restore_stars_btn.setEnabled(False); self.status.setText('●  Rectified stars restored over the starless image'); self.refresh_result_preview()
    def start_graxpert_denoise(self):
        if self.starless_output is None:return
        if getattr(self,'graxpert_worker',None) and self.graxpert_worker.isRunning():return
        if not getattr(self,'_graxpert_model_terms_accepted',False):
            answer=QMessageBox.question(self,'GraXpert AI model terms',
                'GraXpert downloads its denoising model the first time it runs. The model is licensed under CC BY-NC-SA 4.0: non-commercial use only, attribution required, and adapted model weights must use the same license.\n\nReview AI_Tools\\GraXpert\\Denoise-Model-LICENSE.html in the package. Continue only if these terms fit your use.',
                QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)
            if answer!=QMessageBox.StandardButton.Yes:return
            self._graxpert_model_terms_accepted=True
        executable=self._find_graxpert_cli()
        if not executable:
            executable,_=QFileDialog.getOpenFileName(self,'Select the GraXpert executable','','GraXpert (GraXpert.exe);;Executables (*.exe)')
            if not executable:return
        self.graxpert_btn.setEnabled(False); self.remove_stars_btn.setEnabled(False); self.starnet_btn.setEnabled(False)
        self.progress.setRange(0,0); self.proglabel.setText('Starting GraXpert…'); self.status.setText('●  GraXpert AI is denoising the starless image…')
        self.graxpert_worker=GraXpertDenoiseWorker(self.starless_output,self.original_header,executable,self.graxpert_strength.value(),self.graxpert_gpu.isChecked())
        self.graxpert_worker.progress.connect(self.on_graxpert_progress); self.graxpert_worker.denoised.connect(self.on_graxpert_denoised); self.graxpert_worker.failed.connect(self.on_graxpert_failed); self.graxpert_worker.start()
    def on_graxpert_progress(self,value,message):
        if value<0:
            self.progress.setRange(0,0)
        else:
            if self.progress.maximum()==0:self.progress.setRange(0,100)
            self.progress.setValue(value)
        self.proglabel.setText(message)
    def on_graxpert_denoised(self,data):
        self.starless_output=np.asarray(data,dtype=np.float32)
        if self.starless_mode:self.output=self.starless_output
        self.progress.setRange(0,100); self.progress.setValue(100); self.proglabel.setText('GraXpert complete')
        self._set_star_jobs_enabled(True); self.status.setText('●  GraXpert AI denoise complete'); self.refresh_result_preview()
    def on_graxpert_failed(self,error):
        self.progress.setRange(0,100); self.proglabel.setText('GraXpert failed')
        self._set_star_jobs_enabled(True); self.status.setText('●  GraXpert AI denoise failed'); QMessageBox.critical(self,'AI denoise failed',error)
    def save_starless_layer(self):
        if self.starless_output is None:return
        path,selected=QFileDialog.getSaveFileName(self,'Save starless layer',str(Path.home()/'AstroStack_starless.fits'),'FITS32 linear (*.fits);;TIFF32 linear (*.tif *.tiff)')
        if not path:return
        is_tiff='TIFF32' in selected
        if Path(path).suffix.lower() not in ({'.tif','.tiff'} if is_tiff else {'.fits'}): path=str(Path(path).with_suffix('.tif' if is_tiff else '.fits'))
        self.save_starless_btn.setEnabled(False); self.status.setText('●  Saving starless layer…')
        layer_settings={"auto_stretch":False,"color_enhance":False,"auto_dark":False,"denoise":False,"options":{}}
        self.starless_save_worker=ExportWorker(path,self.starless_output,self.original_header,'TIFF32' if is_tiff else 'FITS32',layer_settings)
        self.starless_save_worker.saved.connect(self.on_layer_saved); self.starless_save_worker.failed.connect(self.on_layer_save_failed); self.starless_save_worker.start()
    def save_rectified_star_layer(self):
        if self.rectified_star_output is None or self.star_mask_output is None:return
        path,_=QFileDialog.getSaveFileName(self,'Save rectified stars with transparency',str(Path.home()/'AstroStack_rectified_stars.tif'),'TIFF32 RGBA linear (*.tif *.tiff)')
        if not path:return
        if Path(path).suffix.lower() not in {'.tif','.tiff'}:path=str(Path(path).with_suffix('.tif'))
        self.save_star_layer_btn.setEnabled(False); self.status.setText('●  Saving rectified star layer…')
        self.star_layer_save_worker=StarLayerSaveWorker(path,self.rectified_star_output,self.star_mask_output)
        self.star_layer_save_worker.saved.connect(self.on_layer_saved); self.star_layer_save_worker.failed.connect(self.on_layer_save_failed); self.star_layer_save_worker.start()
    def on_layer_saved(self,path):
        self.save_starless_btn.setEnabled(self.starless_output is not None); self.save_star_layer_btn.setEnabled(self.rectified_star_output is not None)
        self.status.setText(f'●  Saved {Path(path).name}')
    def on_layer_save_failed(self,error):
        self.save_starless_btn.setEnabled(self.starless_output is not None); self.save_star_layer_btn.setEnabled(self.rectified_star_output is not None)
        self.status.setText('●  Layer save failed'); QMessageBox.critical(self,'Layer save failed',error)
    def combine_external_layers(self):
        base,_=QFileDialog.getOpenFileName(self,'Open edited starless background','','Layer images (*.fits *.fit *.fts *.tif *.tiff *.png *.jpg *.jpeg);;All files (*.*)')
        if not base:return
        stars,_=QFileDialog.getOpenFileName(self,'Open edited transparent rectified-star layer','','Star layer (*.tif *.tiff);;All files (*.*)')
        if not stars:return
        self.combine_layers_btn.setEnabled(False); self.status.setText('●  Combining externally edited layers…')
        self.combine_worker=CompositeWorker(base,stars); self.combine_worker.combined.connect(self.on_external_layers_combined); self.combine_worker.failed.connect(self.on_external_layers_failed); self.combine_worker.start()
    def on_external_layers_combined(self,data,header,path):
        self._clear_star_layers(); self.output=np.asarray(data,dtype=np.float32); self.output_header=header
        self.original_output=self.output; self.original_header=header; self.starless_mode=False; self.result_visible=True
        self.clear_object_labels(); self.viewlabel.setText('Combined · '+Path(path).name); self.develop_label.setText('Combined external layers')
        self.combine_layers_btn.setEnabled(True); self.status.setText('●  Edited layers combined'); self.refresh_result_preview()
    def on_external_layers_failed(self,error):
        self.combine_layers_btn.setEnabled(True); self.status.setText('●  Could not combine layers'); QMessageBox.critical(self,'Could not combine layers',error)
    def export(self):
        if self.output is None: QMessageBox.information(self,'No result','Run an integration first.'); return
        formats=[('FITS32','.fits','FITS · 32-bit (*.fits)'),('FITS16','.fits','FITS · 16-bit (*.fits)'),
                 ('TIFF8','.tif','TIFF · 8-bit (*.tif *.tiff)'),('TIFF16','.tif','TIFF · 16-bit (*.tif *.tiff)'),
                 ('TIFF32','.tif','TIFF · 32-bit linear (*.tif *.tiff)'),('JPEG','.jpg','JPEG · 8-bit (*.jpg *.jpeg)')]
        filters=[item[2] for item in formats]
        initial_index=self.output_format.currentIndex()
        group_name=self.result_group.currentText() if self.result_group.isVisible() else ''
        stem=f'AstroStack_{group_name}_master' if group_name else 'AstroStack_result'
        initial_path=str(Path.home()/f'{stem}{formats[initial_index][1]}')
        path,selected_filter=QFileDialog.getSaveFileName(self,'Export integrated image',initial_path,';;'.join(filters),filters[initial_index])
        if not path:return
        selected_index=filters.index(selected_filter) if selected_filter in filters else initial_index
        self.output_format.setCurrentIndex(selected_index)
        fmt,suffix,_=formats[selected_index]
        allowed={'.fits'} if fmt.startswith('FITS') else ({'.tif','.tiff'} if fmt.startswith('TIFF') else {'.jpg','.jpeg'})
        if Path(path).suffix.lower() not in allowed: path=str(Path(path).with_suffix(suffix))
        settings={"auto_stretch":self.auto_stretch.isChecked(),"color_enhance":self.color_enhance.isChecked(),
                  "auto_dark":self.auto_dark.isChecked(),"denoise":self.auto_denoise.isChecked(),"options":self.edit_options()}
        self.top_export_btn.setEnabled(False); self.page_export_btn.setEnabled(False); self.status.setText('●  Exporting…')
        self.export_worker=ExportWorker(path,self.output,self.output_header,fmt,settings)
        self.export_worker.saved.connect(self.on_export_saved); self.export_worker.failed.connect(self.on_export_failed); self.export_worker.start()
    def on_export_saved(self,path):
        self.top_export_btn.setEnabled(True); self.page_export_btn.setEnabled(True); self.status.setText(f'●  Saved {Path(path).name}')
    def on_export_failed(self,error):
        self.top_export_btn.setEnabled(True); self.page_export_btn.setEnabled(True); self.status.setText('●  Export failed'); QMessageBox.critical(self,'Export failed',error)
    def refresh_result_preview(self):
        if self.output is None or not self.result_visible: return
        self._preview_generation+=1
        self._preview_timer.start()

    def _dispatch_preview(self):
        if self.output is None or not self.result_visible: return
        if self._preview_worker is not None and self._preview_worker.isRunning():
            self._preview_pending=True; return
        self._preview_pending=False
        settings={"auto_stretch":self.auto_stretch.isChecked(),"color_enhance":self.color_enhance.isChecked(),
                  "auto_dark":self.auto_dark.isChecked(),"denoise":self.auto_denoise.isChecked(),"options":self.edit_options()}
        worker=PreviewWorker(self._preview_generation,self.output,settings)
        self._preview_worker=worker; worker.rendered.connect(self._preview_ready); worker.failed.connect(self._preview_failed)
        worker.finished.connect(self._preview_finished); worker.start()

    def _preview_ready(self,generation,rendered,lo,hi):
        if generation!=self._preview_generation: return
        self.image.set_image(rendered,rendered=True); self.develop_image.set_image(rendered,rendered=True)
        label='Starless image' if self.starless_mode else (self.result_group.currentText()+' master' if self.result_group.isVisible() else 'Stacked image')
        self.develop_label.setText(f'{label} · display range {lo:.4g} to {hi:.4g}')
        if np.isfinite(lo) and np.isfinite(hi) and hi-lo<=max(abs(hi),abs(lo),1)*1e-7:
            self.status.setText('●  Stack has no visible signal variation'); self.status.setStyleSheet('color:#f0c36c;font-weight:600;')
        elif np.isfinite(lo) and np.isfinite(hi):
            self.status.setText('●  Preview updated'); self.status.setStyleSheet('color:#71d8bc;font-weight:600;')

    def _preview_failed(self,generation,error):
        if generation==self._preview_generation:
            self.status.setText('●  Preview error'); self.proglabel.setText(error)

    def _preview_finished(self):
        self._preview_worker=None
        if self._preview_pending:
            self._preview_pending=False; self._dispatch_preview()
