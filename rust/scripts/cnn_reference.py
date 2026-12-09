"""Dump the detect CNN's embedding tables and reference outputs for random inputs.

Writes raw little-endian float32 files plus shapes.json into OUT so the Rust CNN can be checked
layer by layer against TensorFlow. Seed is fixed.
Usage: cnn_reference.py MODEL_DIR OUT
"""
import json, os, sys
import numpy as np
import tensorflow as tf

model_dir, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
shapes = {}

def save(name, arr):
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    arr.tofile(os.path.join(out, name + ".f32"))
    shapes[name] = list(arr.shape)

m = tf.keras.models.load_model(model_dir, compile=False)
for l in m.layers:
    print(l.name, type(l).__name__, [w.shape for w in l.weights])

core = m.get_layer("core_residual")(tf.constant(np.arange(1025, dtype=np.float32)[:, None]))
res = m.get_layer("embedding_residual")(tf.constant(np.arange(257, dtype=np.float32)[:, None]))
print("core emb", core.shape, "res emb", res.shape)
save("emb_core", np.squeeze(core.numpy()))
save("emb_res", np.squeeze(res.numpy()))
for l in m.layers:
    for i, w in enumerate(l.weights):
        save(f"w__{l.name}__{i}", w.numpy())

rng = np.random.default_rng(12345)
for case, n in (("a", 7), ("b", 300)):
    c = rng.integers(1, 1025, size=(1, n)).astype(np.float32)
    r = rng.integers(1, 257, size=(1, n)).astype(np.float32)
    s = rng.normal(0.0, 1.0, size=(1, n, 20, 1)).astype(np.float32)
    for p in range(n):  # zero padding tail like makeSignalFeature
        k = int(rng.integers(1, 21))
        s[0, p, k:, 0] = 0.0
    save(f"in_core_{case}", c); save(f"in_res_{case}", r); save(f"in_sig_{case}", s)
    sig = tf.saved_model.load(model_dir).signatures["serving_default"]
    print(sig.structured_input_signature, sig.structured_outputs)
    o = sig(input_1=tf.constant(c), input_2=tf.constant(r), input_3=tf.constant(s))
    save(f"out_{case}", list(o.values())[0].numpy())
    try:
        sub = tf.keras.Model(m.inputs, [m.get_layer(x).output for x in ("time_distributed_2", "concatenate", "activation", "add", "activation_30", "conv4")])
        outs = sub([c, r, s])
        for name, x in zip(("gru2", "concat", "act0", "add0", "act30", "conv4"), outs):
            save(f"{name}_{case}", x.numpy())
    except Exception as e:
        print("intermediates failed:", repr(e)[:400])
json.dump(shapes, open(os.path.join(out, "shapes.json"), "w"), indent=0)
print("done")
