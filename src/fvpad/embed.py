"""F3: pretrained ArcFace (InsightFace w600k) embeddings via onnxruntime, cosine matching."""
import cv2
import numpy as np
import onnxruntime as ort


class ArcFaceEmbedder:
    def __init__(self, onnx_path, threads=None, providers=None):
        so = ort.SessionOptions()
        so.log_severity_level = 3
        if threads:
            so.intra_op_num_threads = int(threads)
        self.sess = ort.InferenceSession(str(onnx_path), so,
                                         providers=providers or ["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.fixed_batch = isinstance(self.sess.get_inputs()[0].shape[0], int)

    def _run(self, blob):
        if self.fixed_batch:
            return np.concatenate([self.sess.run(None, {self.inp: blob[i:i + 1]})[0]
                                   for i in range(len(blob))])
        return self.sess.run(None, {self.inp: blob})[0]

    def __call__(self, faces_bgr, flip=False):
        """faces_bgr: list of aligned 112x112 BGR crops -> (N, 512) L2-normalised."""
        if len(faces_bgr) == 0:
            return np.zeros((0, 512), np.float32)
        blob = cv2.dnn.blobFromImages(list(faces_bgr), 1.0 / 127.5, (112, 112),
                                      (127.5, 127.5, 127.5), swapRB=True)
        emb = self._run(blob)
        if flip:
            emb = emb + self._run(np.ascontiguousarray(blob[:, :, :, ::-1]))
        emb = emb / np.linalg.norm(emb, axis=1, keepdims=True).clip(1e-12)
        return emb.astype(np.float32)


def cosine(a, b):
    return np.sum(a * b, axis=-1)
