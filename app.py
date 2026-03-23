"""
BG Swap — Troca de cor de fundo para fotos de estúdio de sapatos.
Simples: upload → cor → processar → baixar.
"""

import io
import zipfile

import streamlit as st
from PIL import Image

from engine import hex_to_rgb, process_image


def stitch_images(img_left: Image.Image, img_right: Image.Image) -> Image.Image:
    """Join two images side by side with zero gap."""
    # Resize to same height if needed
    h = max(img_left.height, img_right.height)
    if img_left.height != h:
        ratio = h / img_left.height
        img_left = img_left.resize(
            (int(img_left.width * ratio), h), Image.LANCZOS
        )
    if img_right.height != h:
        ratio = h / img_right.height
        img_right = img_right.resize(
            (int(img_right.width * ratio), h), Image.LANCZOS
        )

    combined = Image.new("RGB", (img_left.width + img_right.width, h))
    combined.paste(img_left, (0, 0))
    combined.paste(img_right, (img_left.width, 0))
    return combined

# --- Page Config ---
st.set_page_config(page_title="BG Swap", page_icon="🎨", layout="wide")

# --- Sidebar ---
with st.sidebar:
    st.header("🎨 Cor do Fundo")

    bg_hex = st.color_picker("Escolha a cor", "#D5D5D5")
    target_rgb = hex_to_rgb(bg_hex)

    # Color preview
    st.markdown(
        f'<div style="width:100%;height:60px;background:{bg_hex};'
        f'border-radius:8px;border:1px solid #aaa;margin:8px 0;"></div>',
        unsafe_allow_html=True,
    )
    st.markdown(f"**RGB:** {target_rgb[0]}, {target_rgb[1]}, {target_rgb[2]}")
    st.markdown(f"**HEX:** {bg_hex}")

    st.divider()
    st.caption("Formatos: JPG, PNG, WEBP")
    st.caption("Custo: R$ 0,00 (local)")

# --- Header ---
st.title("🎨 BG Swap")
st.caption("Troca de cor de fundo — fotos de estúdio de sapatos")

# --- Upload ---
uploaded_files = st.file_uploader(
    "Upload fotos de sapato",
    type=["jpg", "jpeg", "png", "webp"],
    accept_multiple_files=True,
)

if uploaded_files:
    st.info(f"📁 {len(uploaded_files)} foto(s) selecionada(s)")

    if st.button("🔄 Processar", type="primary", use_container_width=True):
        results = []
        progress = st.progress(0, text="Iniciando...")

        for i, file in enumerate(uploaded_files):
            progress.progress(
                i / len(uploaded_files),
                text=f"Processando {file.name} ({i + 1}/{len(uploaded_files)})...",
            )

            img = Image.open(file)
            result = process_image(img, target_rgb)

            # Store as bytes to avoid memory issues with PIL in session
            buf = io.BytesIO()
            result.save(buf, format="PNG")
            results.append(
                {
                    "name": file.name,
                    "original_bytes": file.getvalue(),
                    "result_bytes": buf.getvalue(),
                    "width": result.size[0],
                    "height": result.size[1],
                }
            )

        progress.progress(1.0, text="Concluído! ✅")
        st.session_state["results"] = results
        st.session_state["bg_hex"] = bg_hex

    # --- Results ---
    if "results" in st.session_state:
        results = st.session_state["results"]
        used_color = st.session_state.get("bg_hex", bg_hex)

        st.success(f"✅ {len(results)} foto(s) processada(s) — fundo: {used_color}")

        for item in results:
            st.subheader(item["name"])
            st.caption(f"{item['width']}×{item['height']}px")

            col1, col2 = st.columns(2)
            with col1:
                st.caption("Original")
                st.image(item["original_bytes"], use_container_width=True)
            with col2:
                st.caption(f"Novo fundo ({used_color})")
                st.image(item["result_bytes"], use_container_width=True)

            # Individual download
            base_name = item["name"].rsplit(".", 1)[0]
            st.download_button(
                f"⬇️ Baixar {item['name']}",
                data=item["result_bytes"],
                file_name=f"bg-swap-{base_name}.png",
                mime="image/png",
                key=f"dl_{item['name']}",
            )
            st.divider()

        # Batch download ZIP
        if len(results) > 1:
            zip_buf = io.BytesIO()
            with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
                for item in results:
                    base_name = item["name"].rsplit(".", 1)[0]
                    zf.writestr(f"bg-swap-{base_name}.png", item["result_bytes"])

            st.download_button(
                "⬇️ Baixar todas (ZIP)",
                data=zip_buf.getvalue(),
                file_name="bg-swap-fotos.zip",
                mime="application/zip",
                use_container_width=True,
            )

else:
    st.markdown(
        """
    ### Como usar
    1. Escolha a **cor do fundo** na barra lateral 🎨
    2. Faça **upload** das fotos de estúdio
    3. Clique em **Processar**
    4. **Baixe** os resultados

    > Preserva sombras, iluminação e dimensões originais.
    > O sapato permanece 100% intocado — só a cor de fundo muda.
    """
    )

# --- Comparar ---
st.divider()
st.header("🔍 Comparar")
st.caption("Coloque duas imagens lado a lado (coladas, sem gap) para comparar cor e resultado")

comp_col1, comp_col2 = st.columns(2)

with comp_col1:
    comp_left = st.file_uploader(
        "Imagem esquerda (referência)",
        type=["jpg", "jpeg", "png", "webp"],
        key="comp_left",
    )

with comp_col2:
    comp_right = st.file_uploader(
        "Imagem direita (resultado)",
        type=["jpg", "jpeg", "png", "webp"],
        key="comp_right",
    )

if comp_left and comp_right:
    img_l = Image.open(comp_left).convert("RGB")
    img_r = Image.open(comp_right).convert("RGB")

    combined = stitch_images(img_l, img_r)

    # Render as single image — zero gap guaranteed
    st.image(combined, use_container_width=True)
    st.caption(
        f"Esquerda: {img_l.width}×{img_l.height}px  |  "
        f"Direita: {img_r.width}×{img_r.height}px"
    )

    # Download comparison
    comp_buf = io.BytesIO()
    combined.save(comp_buf, format="PNG")
    st.download_button(
        "⬇️ Baixar comparação",
        data=comp_buf.getvalue(),
        file_name="bg-swap-comparacao.png",
        mime="image/png",
    )
elif comp_left or comp_right:
    st.info("Faça upload das duas imagens para comparar.")
