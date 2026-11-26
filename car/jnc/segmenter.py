"""Road segmentation inference: TensorRT on the Jetson GPU, with fallbacks.

The ONNX model takes raw BGR pixels as float32 NCHW and returns one road
logit per pixel. Backends, in the order ``auto`` tries them:

  tensorrt     GPU, FP16 engine built once and cached on disk (JetPack 4.x)
  onnxruntime  CPU or GPU, used on laptops for replay and tests
  opencv       OpenCV DNN on the CPU, always available but slow on a Nano
"""

from __future__ import division

import ctypes
import glob
import hashlib
import os
import time

import cv2
import numpy as np


class _CudaRuntime(object):
    """The handful of CUDA runtime calls needed, through ctypes (no pycuda)."""

    H2D, D2H = 1, 2

    def __init__(self):
        names = ["libcudart.so"] + sorted(glob.glob("/usr/local/cuda*/lib64/libcudart.so*"), reverse=True)
        self.lib = None
        for name in names:
            try:
                self.lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if self.lib is None:
            raise RuntimeError("libcudart not found")
        self.lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.lib.cudaFree.argtypes = [ctypes.c_void_p]
        self.lib.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]

    def check(self, code, what):
        if code != 0:
            raise RuntimeError("%s failed with CUDA error %d" % (what, code))

    def malloc(self, size):
        ptr = ctypes.c_void_p()
        self.check(self.lib.cudaMalloc(ctypes.byref(ptr), size), "cudaMalloc")
        return ptr

    def copy_in(self, device, array):
        self.check(self.lib.cudaMemcpy(device, array.ctypes.data, array.nbytes, self.H2D), "cudaMemcpy")

    def copy_out(self, array, device):
        self.check(self.lib.cudaMemcpy(array.ctypes.data, device, array.nbytes, self.D2H), "cudaMemcpy")

    def free(self, ptr):
        self.lib.cudaFree(ptr)


class TensorRTBackend(object):
    name = "tensorrt"

    def __init__(self, onnx_path, cache_dir, fp16=True, log=print):
        import tensorrt as trt
        self.trt = trt
        logger = trt.Logger(trt.Logger.WARNING)
        with open(onnx_path, "rb") as f:
            onnx_bytes = f.read()
        digest = hashlib.sha1(onnx_bytes).hexdigest()[:16]
        tag = "%s-trt%s-%s" % (digest, trt.__version__, "fp16" if fp16 else "fp32")
        engine_path = os.path.join(cache_dir, "road-%s.engine" % tag)
        runtime = trt.Runtime(logger)
        engine = None
        if os.path.isfile(engine_path):
            with open(engine_path, "rb") as f:
                engine = runtime.deserialize_cuda_engine(f.read())
        if engine is None:
            log("Building the TensorRT engine (first run only, about 1-3 minutes)...")
            serialized = self._build(trt, logger, onnx_bytes, fp16)
            if not os.path.isdir(cache_dir):
                os.makedirs(cache_dir)
            with open(engine_path + ".tmp", "wb") as f:
                f.write(serialized)
            os.rename(engine_path + ".tmp", engine_path)
            engine = runtime.deserialize_cuda_engine(serialized)
        if engine is None:
            raise RuntimeError("TensorRT could not load the engine")
        self.engine = engine
        self.context = engine.create_execution_context()
        self.cuda = _CudaRuntime()
        self.inputs, self.outputs, self.bindings = [], [], []
        for name, shape, dtype, is_input in self._io():
            host = np.zeros(shape, dtype=dtype)
            device = self.cuda.malloc(host.nbytes)
            (self.inputs if is_input else self.outputs).append((name, host, device))
            self.bindings.append(int(device.value))
            if hasattr(self.context, "set_tensor_address"):
                self.context.set_tensor_address(name, int(device.value))
        self.input_shape = self.inputs[0][1].shape

    @staticmethod
    def _build(trt, logger, onnx_bytes, fp16):
        builder = trt.Builder(logger)
        flag = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        network = builder.create_network(flag)
        parser = trt.OnnxParser(network, logger)
        if not parser.parse(onnx_bytes):
            errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError("TensorRT ONNX parser: " + "; ".join(errors))
        config = builder.create_builder_config()
        if hasattr(config, "set_memory_pool_limit"):
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 28)
        else:
            config.max_workspace_size = 1 << 28
        if fp16 and builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
        if hasattr(builder, "build_serialized_network"):
            serialized = builder.build_serialized_network(network, config)
            if serialized is None:
                raise RuntimeError("TensorRT engine build failed")
            return bytes(serialized)
        engine = builder.build_engine(network, config)
        if engine is None:
            raise RuntimeError("TensorRT engine build failed")
        return bytes(engine.serialize())

    def _io(self):
        trt, engine = self.trt, self.engine
        if hasattr(engine, "num_io_tensors"):
            for i in range(engine.num_io_tensors):
                name = engine.get_tensor_name(i)
                yield (name, tuple(engine.get_tensor_shape(name)), trt.nptype(engine.get_tensor_dtype(name)),
                       engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT)
        else:
            for i in range(engine.num_bindings):
                yield (engine.get_binding_name(i), tuple(engine.get_binding_shape(i)),
                       trt.nptype(engine.get_binding_dtype(i)), engine.binding_is_input(i))

    def run(self, blob):
        _, host_in, device_in = self.inputs[0]
        np.copyto(host_in, blob.astype(host_in.dtype, copy=False))
        self.cuda.copy_in(device_in, host_in)
        if hasattr(self.context, "execute_v2"):
            ok = self.context.execute_v2(self.bindings)
        else:
            ok = self.context.execute_async_v3(0)
        if not ok:
            raise RuntimeError("TensorRT inference failed")
        _, host_out, device_out = self.outputs[0]
        self.cuda.copy_out(host_out, device_out)
        return host_out.astype(np.float32, copy=False)


class OnnxRuntimeBackend(object):
    name = "onnxruntime"

    def __init__(self, onnx_path):
        import onnxruntime
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                     if p in onnxruntime.get_available_providers()]
        options = onnxruntime.SessionOptions()
        # A few threads only: a large pool spinning next to the control loop
        # starves the Python threads that share the GIL.
        options.intra_op_num_threads = 2
        self.session = onnxruntime.InferenceSession(onnx_path, sess_options=options, providers=providers)
        meta = self.session.get_inputs()[0]
        self.input_name = meta.name
        self.input_shape = tuple(meta.shape)

    def run(self, blob):
        return self.session.run(None, {self.input_name: blob})[0]


class OpenCVBackend(object):
    name = "opencv"

    def __init__(self, onnx_path):
        self.net = cv2.dnn.readNetFromONNX(onnx_path)
        self.input_shape = _onnx_input_shape(onnx_path)

    def run(self, blob):
        self.net.setInput(blob)
        return self.net.forward()


def _onnx_input_shape(path):
    """Input shape from the sidecar JSON written by training, else from onnx."""
    import json
    sidecar = os.path.splitext(path)[0] + ".json"
    try:
        with open(sidecar) as f:
            meta = json.load(f)["input"]
        return (1, 3, int(meta["height"]), int(meta["width"]))
    except (IOError, OSError, KeyError, ValueError):
        pass
    try:
        import onnx
        dims = onnx.load(path).graph.input[0].type.tensor_type.shape.dim
        return tuple(d.dim_value for d in dims)
    except ImportError:
        return (1, 3, 144, 192)


class RoadSegmenter(object):
    """Resizes a camera frame, runs the backend and returns road probability."""

    def __init__(self, onnx_path, backend="auto", cache_dir="~/.cache/jetson_nano_claude", fp16=True, log=print):
        cache_dir = os.path.expanduser(cache_dir)
        order = ["tensorrt", "onnxruntime", "opencv"] if backend == "auto" else [backend]
        errors = []
        self.backend = None
        for name in order:
            try:
                if name == "tensorrt":
                    self.backend = TensorRTBackend(onnx_path, cache_dir, fp16, log)
                elif name == "onnxruntime":
                    self.backend = OnnxRuntimeBackend(onnx_path)
                elif name == "opencv":
                    self.backend = OpenCVBackend(onnx_path)
                break
            except Exception as exc:  # try the next backend
                errors.append("%s: %s" % (name, exc))
        if self.backend is None:
            raise RuntimeError("No inference backend could load %s (%s)" % (onnx_path, " | ".join(errors)))
        self.fallback_errors = errors
        _, _, self.height, self.width = self.backend.input_shape
        self.size = (int(self.width), int(self.height))
        self.last_ms = None
        self.predict(np.zeros((self.height, self.width, 3), np.uint8))

    @property
    def name(self):
        return self.backend.name

    def predict(self, frame_bgr):
        """Road probability (height, width) float32 and the resized frame."""
        start = time.time()
        small = cv2.resize(frame_bgr, self.size, interpolation=cv2.INTER_AREA)
        blob = np.ascontiguousarray(small.transpose(2, 0, 1)[None], dtype=np.float32)
        logits = self.backend.run(blob).reshape(self.height, self.width)
        if not np.isfinite(logits).all():
            raise ValueError("The road model returned non-finite values")
        prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
        self.last_ms = 1000.0 * (time.time() - start)
        return prob.astype(np.float32), small
