"""
BG Swap — Troca de cor de fundo para fotos de estúdio de sapatos.
Simples: upload → cor → processar → baixar.
"""

import io
import json
import logging
import zipfile
from pathlib import Path

import streamlit as st
from PIL import Image

from engine import (
    RATIO_PRESETS,
    canvas_resize,
    compress_image,
    compute_canvas_dims,
    hex_to_rgb,
    load_model,
    process_image,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Constants ---
MAX_FILES = 20
MAX_HISTORY = 10
HISTORY_FILE = Path(__file__).parent / "color_history.json"


# --- Color History (persistent) ---
def load_color_history() -> list[str]:
    """Load color history from persistent JSON file."""
    try:
        if HISTORY_FILE.exists():
            data = json.loads(HISTORY_FILE.read_text())
            return data.get("colors", [])[:MAX_HISTORY]
    except Exception:
        pass
    return []


def save_color_to_history(hex_color: str) -> list[str]:
    """Save color to history — most recent first, deduplicated."""
    history = load_color_history()
    normalized = hex_color.upper()
    history = [c for c in history if c.upper() != normalized]
    history.insert(0, hex_color.upper())
    history = history[:MAX_HISTORY]
    try:
        HISTORY_FILE.write_text(json.dumps({"colors": history}, indent=2))
    except Exception as e:
        logger.warning("Failed to save color history: %s", e)
    return history


# --- Page Config ---
st.set_page_config(page_title="BG Swap", page_icon="🎨", layout="wide")

# --- Full-width CSS ---
st.markdown(
    """
    <style>
    /* Remove Streamlit default padding and max-width */
    .block-container {
        max-width: 100% !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        padding-top: 1rem !important;
    }
    /* Expand main area */
    [data-testid="stAppViewContainer"] {
        max-width: 100% !important;
    }
    /* Sidebar wider */
    [data-testid="stSidebar"] {
        min-width: 280px !important;
        max-width: 320px !important;
    }
    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 24px;
        font-size: 1rem;
    }
    /* Remove top header spacing from HF embed */
    header[data-testid="stHeader"] {
        display: none !important;
    }
    /* Remove footer */
    footer {
        display: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Model Pre-load (critical for cold start) ---
with st.spinner("🔄 Carregando modelo de IA... (primeira vez pode levar ~1 min)"):
    try:
        _session = load_model()
    except Exception as e:
        st.error(f"❌ Falha ao carregar o modelo de IA: {e}")
        st.info("Tente recarregar a página. Se persistir, o Space precisa ser reiniciado.")
        st.stop()


def stitch_images(img_left: Image.Image, img_right: Image.Image) -> Image.Image:
    """Join two images side by side with zero gap."""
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


# --- Initialize active color (from URL or default) ---
if "active_color" not in st.session_state:
    url_color = st.query_params.get("cor", "#E3DFDC")
    st.session_state["active_color"] = url_color


def _compute_preset_offset(
    cw: int, ch: int, iw: int, ih: int, pos: str,
) -> tuple[int, int]:
    margin_x = round(cw * 0.02)
    margin_y = round(ch * 0.02)
    cx = (cw - iw) // 2
    cy = (ch - ih) // 2

    v, h = "center", "center"
    if "-" in pos:
        parts = pos.split("-")
        v = parts[0]
        h = parts[1] if len(parts) > 1 else "center"
    elif pos in ("top", "bottom", "center"):
        v = pos
    elif pos in ("left", "right"):
        h = pos

    x = margin_x if h == "left" else (cw - iw - margin_x if h == "right" else cx)
    y = margin_y if v == "top" else (ch - ih - margin_y if v == "bottom" else cy)
    return x, y


# --- Sidebar ---
with st.sidebar:
    st.header("🎨 Cor do Fundo")

    # --- Color history ---
    history = load_color_history()
    if history:
        st.caption("Cores recentes")

        # Visual swatches grid
        swatch_html = '<div style="display:flex;flex-wrap:wrap;gap:5px;margin-bottom:10px;">'
        for color in history:
            swatch_html += (
                f'<div title="{color}" style="width:36px;height:36px;background:{color};'
                f'border-radius:6px;border:2px solid #ddd;"></div>'
            )
        swatch_html += "</div>"
        st.markdown(swatch_html, unsafe_allow_html=True)

        # Dropdown to select from history
        def _on_history_select():
            sel = st.session_state.get("_hist_sel")
            if sel and sel != "—":
                st.session_state["active_color"] = sel

        st.selectbox(
            "Aplicar cor recente:",
            ["—"] + history,
            key="_hist_sel",
            on_change=_on_history_select,
            label_visibility="collapsed",
        )
        st.divider()

    # --- Color picker ---
    bg_hex = st.color_picker("Escolha a cor", st.session_state["active_color"])
    st.session_state["active_color"] = bg_hex
    target_rgb = hex_to_rgb(bg_hex)

    st.markdown(
        f'<div style="width:100%;height:60px;background:{bg_hex};'
        f'border-radius:8px;border:1px solid #aaa;margin:8px 0;"></div>',
        unsafe_allow_html=True,
    )
    st.markdown(f"**RGB:** {target_rgb[0]}, {target_rgb[1]}, {target_rgb[2]}")
    st.markdown(f"**HEX:** {bg_hex}")

    st.divider()
    st.subheader("📦 Saída")
    max_output_kb = st.number_input(
        "Tamanho máx. saída (KB)",
        min_value=50,
        max_value=20000,
        value=2480,
        step=100,
        help="Fotos processadas serão comprimidas para ficar abaixo desse tamanho",
    )

    # --- Canvas & Position ---
    st.divider()
    st.subheader("📐 Canvas")
    canvas_active = st.toggle("Ativar Canvas", value=False, key="canvas_active")

    canvas_w = 0
    canvas_h = 0
    align_offset = None

    if canvas_active:
        ratio_names = list(RATIO_PRESETS.keys())
        ratio_choice = st.selectbox("Proporção", ratio_names, key="ratio_choice")
        selected_ratio = RATIO_PRESETS[ratio_choice]

        lock_ratio = selected_ratio is not None and ratio_choice != "Custom"

        if "canvas_w" not in st.session_state:
            st.session_state["canvas_w"] = 1080
            st.session_state["canvas_h"] = 1080

        if selected_ratio is not None:
            cw, ch = compute_canvas_dims(
                st.session_state.get("last_img_w", 1080),
                st.session_state.get("last_img_h", 1080),
                selected_ratio,
            )
            st.session_state["canvas_w"] = cw
            st.session_state["canvas_h"] = ch

        # Slider + number_input pareados (Story .3)
        def _sync(src, dst):
            st.session_state[dst] = st.session_state[src]

        col_sw, col_nw = st.columns([3, 1])
        with col_sw:
            st.slider(
                "Largura", 100, 4096,
                value=st.session_state["canvas_w"], key="sl_canvas_w",
                on_change=_sync, args=("sl_canvas_w", "inp_canvas_w"),
            )
        with col_nw:
            st.number_input(
                "W", 100, 4096,
                value=st.session_state["canvas_w"], step=1, key="inp_canvas_w",
                on_change=_sync, args=("inp_canvas_w", "sl_canvas_w"),
                label_visibility="collapsed",
            )
        canvas_w = st.session_state.get("inp_canvas_w", st.session_state["canvas_w"])

        col_sh, col_nh = st.columns([3, 1])
        with col_sh:
            st.slider(
                "Altura", 100, 4096,
                value=st.session_state["canvas_h"], key="sl_canvas_h",
                on_change=_sync, args=("sl_canvas_h", "inp_canvas_h"),
            )
        with col_nh:
            st.number_input(
                "H", 100, 4096,
                value=st.session_state["canvas_h"], step=1, key="inp_canvas_h",
                on_change=_sync, args=("inp_canvas_h", "sl_canvas_h"),
                label_visibility="collapsed",
            )
        canvas_h = st.session_state.get("inp_canvas_h", st.session_state["canvas_h"])

        if lock_ratio and selected_ratio:
            rw, rh = selected_ratio
            if canvas_w != st.session_state["canvas_w"]:
                canvas_h = round(canvas_w * rh / rw)
            elif canvas_h != st.session_state["canvas_h"]:
                canvas_w = round(canvas_h * rw / rh)

        st.session_state["canvas_w"] = canvas_w
        st.session_state["canvas_h"] = canvas_h

        # --- Alignment (Story .2 + .3) ---
        with st.expander("📍 Posição do Sapato", expanded=False):
            pos_grid = st.columns(3)
            positions = [
                ("↖", "top-left"), ("↑", "top"), ("↗", "top-right"),
                ("←", "left"), ("●", "center"), ("→", "right"),
                ("↙", "bottom-left"), ("↓", "bottom"), ("↘", "bottom-right"),
            ]
            for i, (icon, pos) in enumerate(positions):
                with pos_grid[i % 3]:
                    if st.button(icon, key=f"pos_{pos}", use_container_width=True):
                        st.session_state["align_pos"] = pos

            current_pos = st.session_state.get("align_pos", "center")
            st.caption(f"Posição: {current_pos}")

            custom_offset = st.toggle("Offset manual (px)", value=False, key="custom_offset")
            if custom_offset:
                col_sx, col_nx = st.columns([3, 1])
                with col_sx:
                    st.slider(
                        "Offset X", -2000, 4096, value=0, key="sl_off_x",
                        on_change=_sync, args=("sl_off_x", "off_x"),
                    )
                with col_nx:
                    st.number_input(
                        "X", -2000, 4096,
                        value=st.session_state.get("sl_off_x", 0), step=1,
                        key="off_x", label_visibility="collapsed",
                        on_change=_sync, args=("off_x", "sl_off_x"),
                    )
                off_x = st.session_state.get("off_x", 0)

                col_sy, col_ny = st.columns([3, 1])
                with col_sy:
                    st.slider(
                        "Offset Y", -2000, 4096, value=0, key="sl_off_y",
                        on_change=_sync, args=("sl_off_y", "off_y"),
                    )
                with col_ny:
                    st.number_input(
                        "Y", -2000, 4096,
                        value=st.session_state.get("sl_off_y", 0), step=1,
                        key="off_y", label_visibility="collapsed",
                        on_change=_sync, args=("off_y", "sl_off_y"),
                    )
                off_y = st.session_state.get("off_y", 0)
                align_offset = (off_x, off_y)

            if st.button("🔄 Resetar posição", key="reset_pos", use_container_width=True):
                st.session_state["align_pos"] = "center"
                st.session_state["custom_offset"] = False
                for k in ("sl_off_x", "off_x", "sl_off_y", "off_y"):
                    st.session_state.pop(k, None)
                st.rerun()

        # --- Info Panel (Story .3) ---
        img_w = st.session_state.get("last_img_w", 0)
        img_h = st.session_state.get("last_img_h", 0)
        if img_w > 0 and img_h > 0:
            eff_iw = min(img_w, canvas_w)
            eff_ih = min(img_h, canvas_h)
            if img_w > canvas_w or img_h > canvas_h:
                fit_r = min(canvas_w / img_w, canvas_h / img_h)
                eff_iw = int(img_w * fit_r)
                eff_ih = int(img_h * fit_r)
            pos_name = st.session_state.get("align_pos", "center")
            if align_offset is not None:
                ox, oy = align_offset
            else:
                ox, oy = _compute_preset_offset(canvas_w, canvas_h, eff_iw, eff_ih, pos_name)

            st.caption(f"Canvas: {canvas_w}×{canvas_h} px")
            st.caption(f"Foto: {eff_iw}×{eff_ih} px | Pos: X={ox}, Y={oy}")

            # Indicador de corte
            cut_msgs = []
            if ox < 0:
                cut_msgs.append(f"{-ox}px à esquerda")
            if oy < 0:
                cut_msgs.append(f"{-oy}px ao topo")
            if ox + eff_iw > canvas_w:
                cut_msgs.append(f"{ox + eff_iw - canvas_w}px à direita")
            if oy + eff_ih > canvas_h:
                cut_msgs.append(f"{oy + eff_ih - canvas_h}px à base")
            if cut_msgs:
                st.warning(f"⚠️ Sapato cortado: {', '.join(cut_msgs)}")

            # Copiar config
            config_txt = (
                f"Canvas: {canvas_w}x{canvas_h} | "
                f"Posição: X={ox} Y={oy} | "
                f"Ratio: {ratio_choice}"
            )
            st.code(config_txt, language=None)
        else:
            st.caption(f"Canvas: {canvas_w}×{canvas_h} px")

    st.divider()
    st.caption("Formatos: JPG, PNG, WEBP")
    st.caption(f"Máx: {MAX_FILES} fotos por vez")
    st.caption("Custo: R$ 0,00")

# --- Header ---
st.title("🎨 BG Swap")
st.caption("Troca de cor de fundo • Compressão de imagens • Comparação")

tab_swap, tab_compress, tab_compare = st.tabs(["🎨 BG Swap", "📦 Compressor", "🔍 Comparar"])

# =============================================
# TAB 1 — BG Swap
# =============================================
with tab_swap:
    uploaded_files = st.file_uploader(
        "Upload fotos de sapato",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="swap_upload",
    )

    if uploaded_files:
        if len(uploaded_files) > MAX_FILES:
            st.warning(
                f"⚠️ Máximo {MAX_FILES} fotos por vez. "
                f"Apenas as primeiras {MAX_FILES} serão processadas."
            )
            uploaded_files = uploaded_files[:MAX_FILES]

        st.info(f"📁 {len(uploaded_files)} foto(s) selecionada(s)")

        if st.button("🔄 Processar", type="primary", use_container_width=True):
            st.session_state.pop("results", None)
            st.session_state.pop("bg_hex", None)

            results = []
            errors = []
            progress = st.progress(0, text="Iniciando...")

            for i, file in enumerate(uploaded_files):
                progress.progress(
                    i / len(uploaded_files),
                    text=f"Processando {file.name} ({i + 1}/{len(uploaded_files)})...",
                )

                try:
                    img = Image.open(file)
                    original_size = len(file.getvalue())
                    result = process_image(img, target_rgb, session=_session)

                    st.session_state["last_img_w"] = result.width
                    st.session_state["last_img_h"] = result.height

                    if canvas_active and canvas_w > 0 and canvas_h > 0:
                        offset = align_offset
                        if offset is None:
                            offset = _compute_preset_offset(
                                canvas_w, canvas_h,
                                result.width, result.height,
                                st.session_state.get("align_pos", "center"),
                            )
                        result = canvas_resize(
                            result, canvas_w, canvas_h, target_rgb,
                            align_offset=offset,
                        )

                    result_bytes, quality, final_dims = compress_image(
                        result, target_kb=max_output_kb
                    )
                    results.append({
                        "name": file.name,
                        "original_bytes": file.getvalue(),
                        "result_bytes": result_bytes,
                        "original_size": original_size,
                        "result_size": len(result_bytes),
                        "quality": quality,
                        "width": final_dims[0],
                        "height": final_dims[1],
                    })
                except Exception as e:
                    logger.error("Failed to process %s: %s", file.name, e)
                    errors.append(f"{file.name}: {e}")

            progress.progress(1.0, text="Concluído! ✅")

            if errors:
                st.error(
                    f"❌ {len(errors)} foto(s) falharam:\n\n"
                    + "\n".join(f"- {err}" for err in errors)
                )

            if results:
                st.session_state["results"] = results
                st.session_state["bg_hex"] = bg_hex
                save_color_to_history(bg_hex)
                st.query_params["cor"] = bg_hex

        # --- Results ---
        if "results" in st.session_state:
            results = st.session_state["results"]
            used_color = st.session_state.get("bg_hex", bg_hex)

            st.success(f"✅ {len(results)} foto(s) processada(s) — fundo: {used_color}")

            for item in results:
                st.subheader(item["name"])

                orig_kb = item["original_size"] / 1024
                result_kb = item["result_size"] / 1024
                met1, met2, met3 = st.columns(3)
                met1.metric("Original", f"{orig_kb:.0f} KB")
                met2.metric("Resultado", f"{result_kb:.0f} KB")
                met3.metric("Qualidade JPEG", f"{item['quality']}%")

                col1, col2 = st.columns(2)
                with col1:
                    st.caption("Original")
                    st.image(item["original_bytes"], use_container_width=True)
                with col2:
                    st.caption(f"Novo fundo ({used_color})")
                    st.image(item["result_bytes"], use_container_width=True)

                base_name = item["name"].rsplit(".", 1)[0]
                st.download_button(
                    f"⬇️ Baixar {item['name']}",
                    data=item["result_bytes"],
                    file_name=f"bg-swap-{base_name}.jpg",
                    mime="image/jpeg",
                    key=f"dl_{item['name']}",
                )
                st.divider()

            if len(results) > 1:
                zip_buf = io.BytesIO()
                with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
                    for item in results:
                        base_name = item["name"].rsplit(".", 1)[0]
                        zf.writestr(f"bg-swap-{base_name}.jpg", item["result_bytes"])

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

# =============================================
# TAB 2 — Compressor
# =============================================
with tab_compress:
    st.subheader("📦 Compressor de Imagens")
    st.caption("Comprima fotos para o tamanho que precisar — em lote")

    # Settings
    comp_settings_col1, comp_settings_col2 = st.columns(2)
    with comp_settings_col1:
        target_kb = st.number_input(
            "Tamanho máximo (KB)",
            min_value=50,
            max_value=20000,
            value=2048,
            step=100,
            help="Cada foto será comprimida para ficar abaixo desse tamanho",
        )
    with comp_settings_col2:
        min_quality = st.slider(
            "Qualidade mínima",
            min_value=5,
            max_value=50,
            value=10,
            help="Qualidade JPEG mínima aceita. Abaixo disso, reduz dimensões.",
        )

    comp_files = st.file_uploader(
        "Upload fotos para comprimir",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="comp_upload",
    )

    if comp_files:
        if len(comp_files) > MAX_FILES:
            st.warning(
                f"⚠️ Máximo {MAX_FILES} fotos por vez. "
                f"Apenas as primeiras {MAX_FILES} serão processadas."
            )
            comp_files = comp_files[:MAX_FILES]

        st.info(f"📁 {len(comp_files)} foto(s) selecionada(s)")

        if st.button("📦 Comprimir", type="primary", use_container_width=True):
            st.session_state.pop("comp_results", None)

            comp_results = []
            comp_errors = []
            progress = st.progress(0, text="Iniciando compressão...")

            for i, file in enumerate(comp_files):
                progress.progress(
                    i / len(comp_files),
                    text=f"Comprimindo {file.name} ({i + 1}/{len(comp_files)})...",
                )

                try:
                    img = Image.open(file)
                    original_size = len(file.getvalue())

                    compressed_bytes, quality, final_dims = compress_image(
                        img, target_kb=target_kb, min_quality=min_quality
                    )

                    comp_results.append({
                        "name": file.name,
                        "original_bytes": file.getvalue(),
                        "compressed_bytes": compressed_bytes,
                        "original_size": original_size,
                        "compressed_size": len(compressed_bytes),
                        "quality": quality,
                        "original_dims": img.size,
                        "final_dims": final_dims,
                    })
                except Exception as e:
                    logger.error("Failed to compress %s: %s", file.name, e)
                    comp_errors.append(f"{file.name}: {e}")

            progress.progress(1.0, text="Compressão concluída! ✅")

            if comp_errors:
                st.error(
                    f"❌ {len(comp_errors)} foto(s) falharam:\n\n"
                    + "\n".join(f"- {err}" for err in comp_errors)
                )

            if comp_results:
                st.session_state["comp_results"] = comp_results

        # --- Compression Results ---
        if "comp_results" in st.session_state:
            comp_results = st.session_state["comp_results"]

            total_original = sum(r["original_size"] for r in comp_results)
            total_compressed = sum(r["compressed_size"] for r in comp_results)
            total_saved = total_original - total_compressed
            pct = (total_saved / total_original * 100) if total_original > 0 else 0

            st.success(
                f"✅ {len(comp_results)} foto(s) comprimida(s) — "
                f"economia total: {total_saved / 1024:.0f} KB ({pct:.1f}%)"
            )

            for item in comp_results:
                orig_kb = item["original_size"] / 1024
                comp_kb = item["compressed_size"] / 1024
                saved_pct = (
                    (item["original_size"] - item["compressed_size"])
                    / item["original_size"]
                    * 100
                ) if item["original_size"] > 0 else 0

                st.subheader(item["name"])

                met_col1, met_col2, met_col3, met_col4 = st.columns(4)
                met_col1.metric("Original", f"{orig_kb:.0f} KB")
                met_col2.metric("Comprimido", f"{comp_kb:.0f} KB")
                met_col3.metric("Economia", f"{saved_pct:.1f}%")
                met_col4.metric("Qualidade", f"{item['quality']}%")

                if item["original_dims"] != item["final_dims"]:
                    st.caption(
                        f"⚠️ Dimensões reduzidas: "
                        f"{item['original_dims'][0]}×{item['original_dims'][1]} → "
                        f"{item['final_dims'][0]}×{item['final_dims'][1]}"
                    )

                col1, col2 = st.columns(2)
                with col1:
                    st.caption("Original")
                    st.image(item["original_bytes"], use_container_width=True)
                with col2:
                    st.caption(f"Comprimido ({comp_kb:.0f} KB)")
                    st.image(item["compressed_bytes"], use_container_width=True)

                base_name = item["name"].rsplit(".", 1)[0]
                st.download_button(
                    f"⬇️ Baixar {item['name']}",
                    data=item["compressed_bytes"],
                    file_name=f"comp-{base_name}.jpg",
                    mime="image/jpeg",
                    key=f"comp_dl_{item['name']}",
                )
                st.divider()

            # Batch download ZIP
            if len(comp_results) > 1:
                zip_buf = io.BytesIO()
                with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
                    for item in comp_results:
                        base_name = item["name"].rsplit(".", 1)[0]
                        zf.writestr(f"comp-{base_name}.jpg", item["compressed_bytes"])

                st.download_button(
                    "⬇️ Baixar todas (ZIP)",
                    data=zip_buf.getvalue(),
                    file_name="comprimidas.zip",
                    mime="application/zip",
                    use_container_width=True,
                )

    else:
        st.markdown(
            """
        ### Como usar
        1. Defina o **tamanho máximo** em KB (padrão: 2048 KB)
        2. Faça **upload** das fotos
        3. Clique em **Comprimir**
        4. **Baixe** os resultados

        > Usa compressão JPEG inteligente com busca binária na qualidade.
        > Se a qualidade mínima não for suficiente, reduz dimensões proporcionalmente.
        """
        )

# =============================================
# TAB 3 — Comparar
# =============================================
with tab_compare:
    st.subheader("🔍 Comparar")
    st.caption(
        "Coloque duas imagens lado a lado (coladas, sem gap) "
        "para comparar cor e resultado"
    )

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
        try:
            img_l = Image.open(comp_left).convert("RGB")
            img_r = Image.open(comp_right).convert("RGB")

            combined = stitch_images(img_l, img_r)

            st.image(combined, use_container_width=True)
            st.caption(
                f"Esquerda: {img_l.width}×{img_l.height}px  |  "
                f"Direita: {img_r.width}×{img_r.height}px"
            )

            comp_buf = io.BytesIO()
            combined.save(comp_buf, format="PNG")
            st.download_button(
                "⬇️ Baixar comparação",
                data=comp_buf.getvalue(),
                file_name="bg-swap-comparacao.png",
                mime="image/png",
            )
        except Exception as e:
            st.error(f"Erro ao comparar imagens: {e}")
    elif comp_left or comp_right:
        st.info("Faça upload das duas imagens para comparar.")
