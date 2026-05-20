"""
MSCLAP Embedding Visualisation Toolkit
-------------------------------------
Features:
✅ 3D embedding visualisation (UMAP)
✅ Audio vs Text separation
✅ Class-coloured points
✅ Lines between matching pairs
✅ Cosine similarity heatmap
✅ Animation over training steps

AUTHOR: Ready-to-use research utility
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
import umap
import plotly.graph_objects as go

# ==========================================================
# 🔧 INPUTS (REPLACE WITH YOUR DATA)
# ==========================================================

# ---- SINGLE STEP (required)
# Shape: (N, D)
audio_embeddings = np.random.randn(100, 512)
text_embeddings = np.random.randn(100, 512)

# Labels per pair
labels = np.array(["class_" + str(i % 5) for i in range(100)])

# ---- MULTIPLE STEPS (for animation)
# List of embedding snapshots
all_audio_embeddings = [audio_embeddings + np.random.randn(*audio_embeddings.shape)*0.1*i for i in range(5)]
all_text_embeddings = [text_embeddings + np.random.randn(*text_embeddings.shape)*0.1*i for i in range(5)]

# ==========================================================
# 🎨 COLOUR SETUP
# ==========================================================

def get_colors(labels):
    import matplotlib.pyplot as plt
    unique = list(set(labels))
    cmap = plt.cm.get_cmap('tab10', len(unique))
    
    mapping = {
        label: f'rgb({int(cmap(i)[0]*255)}, {int(cmap(i)[1]*255)}, {int(cmap(i)[2]*255)})'
        for i, label in enumerate(unique)
    }
    return [mapping[l] for l in labels], mapping

colors, label_map = get_colors(labels)

# ==========================================================
# 📊 3D VISUALISATION (STATIC)
# ==========================================================

def plot_3d(audio_emb, text_emb, labels):
    combined = np.vstack([audio_emb, text_emb])
    reducer = umap.UMAP(n_components=3, random_state=42)
    reduced = reducer.fit_transform(combined)

    n = len(audio_emb)
    a_3d = reduced[:n]
    t_3d = reduced[n:]

    colors, _ = get_colors(labels)

    fig = go.Figure()

    # Audio
    fig.add_trace(go.Scatter3d(
        x=a_3d[:, 0], y=a_3d[:, 1], z=a_3d[:, 2],
        mode='markers',
        marker=dict(size=6, color=colors, symbol='circle'),
        name='Audio',
        text=labels
    ))

    # Text
    fig.add_trace(go.Scatter3d(
        x=t_3d[:, 0], y=t_3d[:, 1], z=t_3d[:, 2],
        mode='markers',
        marker=dict(size=5, color=colors, symbol='diamond'),
        name='Text',
        text=labels
    ))

    # Lines
    for i in range(n):
        fig.add_trace(go.Scatter3d(
            x=[a_3d[i, 0], t_3d[i, 0]],
            y=[a_3d[i, 1], t_3d[i, 1]],
            z=[a_3d[i, 2], t_3d[i, 2]],
            mode='lines',
            line=dict(color=colors[i], width=2),
            showlegend=False
        ))

    fig.update_layout(title="3D Audio–Text Embedding Alignment")
    fig.show()

# ==========================================================
# 🔥 COSINE SIMILARITY HEATMAP
# ==========================================================

def plot_heatmap(audio_emb, text_emb, labels):
    sim = cosine_similarity(audio_emb, text_emb)

    # Sort by labels for better structure
    idx = np.argsort(labels)
    sim = sim[idx][:, idx]

    plt.figure(figsize=(8, 6))
    plt.imshow(sim, aspect='auto')
    plt.colorbar(label="Cosine similarity")
    plt.title("Audio–Text Cosine Similarity")
    plt.xlabel("Text")
    plt.ylabel("Audio")
    plt.tight_layout()
    plt.show()

    print("Mean diagonal similarity:", np.mean(np.diag(sim)))

# ==========================================================
# 🎞️ ANIMATION (3D EMBEDDINGS)
# ==========================================================

def animate_embeddings(all_audio, all_text):
    frames = []

    for step, (a_emb, t_emb) in enumerate(zip(all_audio, all_text)):
        combined = np.vstack([a_emb, t_emb])

        reducer = umap.UMAP(n_components=3, random_state=42)
        reduced = reducer.fit_transform(combined)

        n = len(a_emb)
        a_3d = reduced[:n]
        t_3d = reduced[n:]

        frame_data = [
            go.Scatter3d(
                x=a_3d[:, 0], y=a_3d[:, 1], z=a_3d[:, 2],
                mode='markers',
                marker=dict(size=5, color='blue'),
                name='Audio'
            ),
            go.Scatter3d(
                x=t_3d[:, 0], y=t_3d[:, 1], z=t_3d[:, 2],
                mode='markers',
                marker=dict(size=5, color='red'),
                name='Text'
            )
        ]

        # Add pair lines
        for i in range(n):
            frame_data.append(go.Scatter3d(
                x=[a_3d[i, 0], t_3d[i, 0]],
                y=[a_3d[i, 1], t_3d[i, 1]],
                z=[a_3d[i, 2], t_3d[i, 2]],
                mode='lines',
                line=dict(color='gray', width=1),
                showlegend=False
            ))

        frames.append(go.Frame(data=frame_data, name=f"step_{step}"))

    fig = go.Figure(
        data=frames[0].data,
        frames=frames
    )

    fig.update_layout(
        title="Training Evolution (3D Embeddings)",
        updatemenus=[{
            "type": "buttons",
            "buttons": [{"label": "Play", "method": "animate", "args": [None]}]
        }]
    )

    fig.show()

# ==========================================================
# 🎞️ HEATMAP ANIMATION
# ==========================================================

def animate_heatmaps(all_audio, all_text):
    import matplotlib.animation as animation

    fig, ax = plt.subplots()

    def update(i):
        ax.clear()
        sim = cosine_similarity(all_audio[i], all_text[i])
        ax.imshow(sim)
        ax.set_title(f"Step {i}")

    ani = animation.FuncAnimation(fig, update, frames=len(all_audio))
    plt.show()

# ==========================================================
# 🚀 RUN EVERYTHING
# ==========================================================

if __name__ == "__main__":
    print("Running visualisations...")

    plot_3d(audio_embeddings, text_embeddings, labels)
    plot_heatmap(audio_embeddings, text_embeddings, labels)

    animate_embeddings(all_audio_embeddings, all_text_embeddings)
    animate_heatmaps(all_audio_embeddings, all_text_embeddings)