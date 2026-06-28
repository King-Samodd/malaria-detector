import gradio as gr
import numpy as np
import tensorflow as tf
import cv2

IMG_SIZE = 128
model = tf.keras.models.load_model('malaria_cnn_model.keras')

last_conv = None
for layer in reversed(model.layers):
    if 'conv2d' in layer.name:
        last_conv = layer.name
        break

def predict_and_explain(input_image):
    if input_image is None:
        return "No image uploaded.", None

    img = tf.image.resize(input_image, (IMG_SIZE, IMG_SIZE))
    img = tf.cast(img, tf.float32) / 255.0
    img_array = np.expand_dims(img.numpy(), axis=0)

    pred_prob = model.predict(img_array, verbose=0)[0][0]
    confidence = float(pred_prob if pred_prob > 0.5 else 1 - pred_prob)

    if confidence < 0.70:
        return "⚠️ This doesn't look like a blood smear cell. Please upload a proper microscopy image.", None

    label = "Uninfected" if pred_prob > 0.5 else "Infected"

    img_tensor = tf.cast(img_array, tf.float32)
    conv_output = None
    with tf.GradientTape() as tape:
        x = img_tensor
        for layer in model.layers:
            x = layer(x)
            if layer.name == last_conv:
                conv_output = x
                tape.watch(conv_output)
        loss = x[:, 0]
    grads = tape.gradient(loss, conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = conv_output[0] @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.math.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val
    heatmap = heatmap.numpy()

    img_np = img.numpy()
    h_resized = cv2.resize(heatmap, (img_np.shape[1], img_np.shape[0]))
    h_color = cv2.applyColorMap(np.uint8(255 * h_resized), cv2.COLORMAP_JET)
    h_color = cv2.cvtColor(h_color, cv2.COLOR_BGR2RGB)
    overlay = np.uint8(np.clip(h_color * 0.4 + img_np * 255 * 0.6, 0, 255))

    return f"Prediction: {label} (confidence: {confidence:.2%})", overlay

demo = gr.Interface(
    fn=predict_and_explain,
    inputs=gr.Image(type="numpy", label="Upload a blood smear cell image"),
    outputs=[gr.Textbox(label="Result"), gr.Image(label="Grad-CAM Heatmap")],
    title="Automated Malaria Detection System",
    description="Upload a single blood smear cell image to detect malaria parasites. Accuracy: 96.15% | AUC: 99.19% | Trained on 27,558 NIH cell images."
)

demo.launch()