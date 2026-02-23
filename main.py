"""  
main.py  
  
Streamlit app for:  
- Upload/select image from Azure Blob  
- (NEW) Vector search images via Azure AI Search (text -> embedding -> vector query)  
- Run vision pipeline (row detect + crop + product detect)  
- Run agentic LLM chain on row images  
- Display final answer + reasoning + pipeline visuals  
"""  
  
from __future__ import annotations  
  
import os  
import re  
import json  
import time  
import uuid  
import shutil  
import logging  
import base64  
import urllib.parse  
import asyncio  
from pathlib import Path  
from typing import Dict, List, Optional, Tuple  
  
import streamlit as st  
import aiohttp  
  
from azure.storage.blob import BlobServiceClient  
from azure.core.credentials import AzureKeyCredential  
from azure.search.documents import SearchClient  
from azure.search.documents.models import VectorizedQuery  
  
from detect_crop import detect_and_crop_rows, annotate_rows_with_yolo  
from llm_processing import create_llm_orchestrator  
  
logger = logging.getLogger(__name__)  
  
# ---------------------------------------------------------------------  
# CONFIG (env-first, optional key.py fallback)  
# ---------------------------------------------------------------------  
def _env(name: str, default: Optional[str] = None) -> str:  
    v = os.getenv(name, default)  
    return v or ""  
  
  
def load_app_settings() -> Dict[str, str]:  
    settings = {  
        # Blob (your existing)  
        "AZURE_BLOB_CONN": _env("AZURE_BLOB_CONN", ""),  
        "AZURE_BLOB_CONTAINER": _env("AZURE_BLOB_CONTAINER", ""),  
        "UPLOAD_DIR": _env("UPLOAD_DIR", "Input"),  
  
        # (NEW) Azure AI Search  
        "AZURE_SEARCH_ENDPOINT1": _env("AZURE_SEARCH_ENDPOINT1", ""),  
        "AZURE_SEARCH_ADMIN_KEY1": _env("AZURE_SEARCH_ADMIN_KEY1", ""),  
        "AZURE_SEARCH_INDEX_NAME2": _env("AZURE_SEARCH_INDEX_NAME2", ""),  
  
        # (NEW) Azure AI Vision (for query embeddings)  
        "AZURE_AI_VISION_API_KEY": _env("AZURE_AI_VISION_API_KEY", ""),  
        "AZURE_AI_VISION_REGION": _env("AZURE_AI_VISION_REGION", ""),  
        "AZURE_AI_VISION_ENDPOINT": _env("AZURE_AI_VISION_ENDPOINT", ""),  # optional  
    }  
  
    # optional key.py fallback  
    if not settings["AZURE_BLOB_CONN"] or not settings["AZURE_BLOB_CONTAINER"]:  
        try:  
            from key import AZURE_BLOB_CONN, AZURE_BLOB_CONTAINER  # type: ignore  
            settings["AZURE_BLOB_CONN"] = settings["AZURE_BLOB_CONN"] or AZURE_BLOB_CONN  
            settings["AZURE_BLOB_CONTAINER"] = settings["AZURE_BLOB_CONTAINER"] or AZURE_BLOB_CONTAINER  
        except Exception:  
            pass  
  
    if not settings["AZURE_BLOB_CONN"]:  
        raise RuntimeError("AZURE_BLOB_CONN missing (env or key.py).")  
    if not settings["AZURE_BLOB_CONTAINER"]:  
        raise RuntimeError("AZURE_BLOB_CONTAINER missing (env or key.py).")  
  
    return settings  
  
  
SAFE_BLOB_NAME_RE = re.compile(r"[^a-zA-Z0-9_\-./]+")  
  
  
def sanitize_blob_name(name: str) -> str:  
    """Prevent odd characters and path traversal. Keeps folder-like slashes but removes weird chars."""  
    name = name.replace("\\", "/")  
    name = SAFE_BLOB_NAME_RE.sub("_", name)  
    name = name.lstrip("/").replace("../", "_").replace("..", "_")  
    return name  
  
  
def _b64key(s: str) -> str:  
    return base64.urlsafe_b64encode(s.encode("utf-8")).decode("ascii")  
  
  
# ---------------------------------------------------------------------  
# CACHED SINGLETONS  
# ---------------------------------------------------------------------  
@st.cache_resource  
def get_blob_service() -> BlobServiceClient:  
    s = load_app_settings()  
    return BlobServiceClient.from_connection_string(s["AZURE_BLOB_CONN"])  
  
  
@st.cache_resource  
def get_blob_container():  
    s = load_app_settings()  
    blob_service_client = get_blob_service()  
    return blob_service_client.get_container_client(s["AZURE_BLOB_CONTAINER"])  
  
  
@st.cache_resource  
def get_search_client() -> SearchClient:  
    s = load_app_settings()  
    if not (s["AZURE_SEARCH_ENDPOINT1"] and s["AZURE_SEARCH_ADMIN_KEY1"] and s["AZURE_SEARCH_INDEX_NAME2"]):  
        raise RuntimeError(  
            "Azure AI Search env missing. Set AZURE_SEARCH_ENDPOINT1, AZURE_SEARCH_ADMIN_KEY1, AZURE_SEARCH_INDEX_NAME2."  
        )  
    return SearchClient(  
        endpoint=s["AZURE_SEARCH_ENDPOINT1"],  
        index_name=s["AZURE_SEARCH_INDEX_NAME2"],  
        credential=AzureKeyCredential(s["AZURE_SEARCH_ADMIN_KEY1"]),  
    )  
  
  
@st.cache_resource  
def get_llm():  
    # builds agents once per Streamlit process  
    return create_llm_orchestrator()  
  
  
# ---------------------------------------------------------------------  
# BLOB HELPERS  
# ---------------------------------------------------------------------  
def list_blobs_images(container_client) -> List[str]:  
    out = []  
    for blob in container_client.list_blobs():  
        name = blob.name  
        if name.lower().endswith((".jpg", ".jpeg", ".png")):  
            out.append(name)  
    return out  
  
  
def download_blob_bytes(container_client, blob_name: str) -> bytes:  
    blob_client = container_client.get_blob_client(blob_name)  
    return blob_client.download_blob().readall()  
  
  
def download_blob_bytes_any_container(blob_service: BlobServiceClient, container: str, blob_name: str) -> bytes:  
    bc = blob_service.get_blob_client(container=container, blob=blob_name)  
    return bc.download_blob().readall()  
  
  
# ---------------------------------------------------------------------  
# Azure AI Vision (text embedding) + Azure AI Search (vector query)  
# ---------------------------------------------------------------------  
def _normalize_region(r: str) -> str:  
    return r.strip().lower().replace(" ", "") if r else r  
  
  
def _vision_url(region: str, endpoint: str, url_path: str) -> str:  
    if endpoint and endpoint.strip():  
        parsed = urllib.parse.urlparse(endpoint.strip())  
        if not parsed.netloc:  
            raise ValueError(f"Invalid AZURE_AI_VISION_ENDPOINT: {endpoint}")  
        return f"{endpoint.rstrip('/')}{url_path}"  
    host = f"{region}.api.cognitive.microsoft.com"  
    return f"https://{host}{url_path}"  
  
  
async def _embed_text_async(prompt: str, api_key: str, region: str, endpoint: str) -> List[float]:  
    headers = {"Ocp-Apim-Subscription-Key": api_key, "Content-Type": "application/json"}  
    params = urllib.parse.urlencode({"model-version": "2023-04-15"})  
    url_path = f"/computervision/retrieval:vectorizeText?api-version=2024-02-01&{params}"  
    url = _vision_url(region, endpoint, url_path)  
  
    async with aiohttp.ClientSession() as session:  
        async with session.post(url, headers=headers, json={"text": prompt}, timeout=60) as resp:  
            if resp.status != 200:  
                raise RuntimeError(f"Vision vectorizeText failed {resp.status}: {await resp.text()}")  
            data = await resp.json()  
  
    vec = data.get("vector")  
    if not isinstance(vec, list):  
        raise RuntimeError("No 'vector' in Vision response.")  
    return vec  
  
  
def _run_coro(coro):  
    """Safe-ish helper for Streamlit: run coroutine even if a loop exists."""  
    try:  
        asyncio.get_running_loop()  
        # If a loop is running, use a new private loop  
        loop = asyncio.new_event_loop()  
        try:  
            return loop.run_until_complete(coro)  
        finally:  
            loop.close()  
    except RuntimeError:  
        return asyncio.run(coro)  
  
  
@st.cache_data(ttl=3600, show_spinner=False)  
def embed_query_text(prompt: str) -> List[float]:  
    s = load_app_settings()  
    if not (s["AZURE_AI_VISION_API_KEY"] and s["AZURE_AI_VISION_REGION"]):  
        raise RuntimeError("Vision env missing. Set AZURE_AI_VISION_API_KEY and AZURE_AI_VISION_REGION.")  
    region = _normalize_region(s["AZURE_AI_VISION_REGION"])  
    endpoint = s["AZURE_AI_VISION_ENDPOINT"]  
    return _run_coro(_embed_text_async(prompt, s["AZURE_AI_VISION_API_KEY"], region, endpoint))  
  
  
def vector_search_blobs(prompt: str, top_k: int) -> List[Dict]:  
    """  
    Returns: [{score, container, blob_name}, ...]  
    Assumes your index documents contain fields: container, blob_name, image_vector.  
    """  
    sc = get_search_client()  
    query_vec = embed_query_text(prompt)  
  
    vq = VectorizedQuery(vector=query_vec, k_nearest_neighbors=top_k, fields="image_vector")  
    results = sc.search(  
        search_text="",  
        vector_queries=[vq],  
        select=["container", "blob_name"],  
        top=top_k,  
    )  
  
    out = []  
    for r in results:  
        out.append(  
            {  
                "score": r.get("@search.score"),  
                "container": r.get("container"),  
                "blob_name": r.get("blob_name"),  
            }  
        )  
    return out  
  
  
# ---------------------------------------------------------------------  
# TEMP DIR HELPERS (per-session, concurrency-safe)  
# ---------------------------------------------------------------------  
def ensure_session_run_dirs() -> Dict[str, Path]:  
    if "run_id" not in st.session_state or not st.session_state["run_id"]:  
        st.session_state["run_id"] = str(uuid.uuid4())  
  
    run_id = st.session_state["run_id"]  
    root = Path("temp_run") / run_id  
  
    dirs = {  
        "ROOT": root,  
        "ROW_DIR": root / "cropped_rows",  
        "ANNOTATED_DIR": root / "annotated_rows",  
        "SUMMARY_OUT": root / "shelf_summary.jpg",  
    }  
  
    for k, p in dirs.items():  
        if k.endswith("_DIR") or k == "ROOT":  
            p.mkdir(parents=True, exist_ok=True)  
  
    return dirs  
  
  
def reset_run_dirs():  
    if "run_id" in st.session_state and st.session_state["run_id"]:  
        root = Path("temp_run") / st.session_state["run_id"]  
        if root.exists():  
            shutil.rmtree(root, ignore_errors=True)  
    st.session_state["run_id"] = str(uuid.uuid4())  
    ensure_session_run_dirs()  
  
  
# ---------------------------------------------------------------------  
# VISION + LLM PROCESSING  
# ---------------------------------------------------------------------  
def process_image_once(image_path: str, dirs: Dict[str, Path]) -> Tuple[List[str], List[Dict], Optional[str], Dict[str, float]]:  
    timings: Dict[str, float] = {}  
    t0 = time.time()  
  
    row_paths, error = detect_and_crop_rows(  
        image_path=image_path,  
        summary_out=str(dirs["SUMMARY_OUT"]),  
        crop_dir=str(dirs["ROW_DIR"]),  
    )  
    timings["Row detection + cropping"] = time.time() - t0  
  
    if error:  
        return [], [], error, timings  
    if not row_paths:  
        return [], [], "No cropped rows produced.", timings  
  
    t1 = time.time()  
    annotated_paths, row_counts = annotate_rows_with_yolo(  
        row_paths=row_paths,  
        output_dir=str(dirs["ANNOTATED_DIR"]),  
    )  
    timings["Product detection"] = time.time() - t1  
    timings["Total vision pipeline"] = timings["Row detection + cropping"] + timings["Product detection"]  
  
    return annotated_paths, row_counts, None, timings  
  
  
# ---------------------------------------------------------------------  
# STREAMLIT UI  
# ---------------------------------------------------------------------  
def main():  
    logging.basicConfig(level=logging.INFO)  
  
    st.set_page_config(page_title="Planogram Vision Agent", layout="wide")  
    st.markdown("<h1 style='text-align:center;'>Planogram Vision Agent</h1>", unsafe_allow_html=True)  
    st.markdown("---")  
  
    s = load_app_settings()  
    upload_dir = Path(s["UPLOAD_DIR"])  
    upload_dir.mkdir(parents=True, exist_ok=True)  
  
    # Session state init  
    for key in [  
        "file_path",  
        "image_processed",  
        "annotated_paths",  
        "row_counts",  
        "final_answer",  
        "final_reasoning",  
        "latency_stats",  
        "vector_results",         # NEW  
        "vector_query_text",      # NEW  
        "vector_top_k",           # NEW  
    ]:  
        st.session_state.setdefault(key, None)  
  
    dirs = ensure_session_run_dirs()  
  
    container_client = get_blob_container()  
    blob_service = get_blob_service()  
    llm = get_llm()  
  
    st.markdown("## 📤 Upload or Select Image")  
  
    mode = st.radio("Choose Input Mode:", ["📤 Upload File", "📁 Select From Blob"], horizontal=True)  
    blob_files = list_blobs_images(container_client)  
  
    if mode == "📁 Select From Blob":  
        left_col, right_col = st.columns([3, 1])  
    else:  
        left_col = st.container()  
        right_col = None  
  
    # ================= LEFT =================  
    with left_col:  
        file_to_use: Optional[str] = None  
  
        if mode == "📤 Upload File":  
            uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])  
            if uploaded_file:  
                dest = upload_dir / sanitize_blob_name(uploaded_file.name)  
                dest.parent.mkdir(parents=True, exist_ok=True)  
                with open(dest, "wb") as f:  
                    f.write(uploaded_file.read())  
                file_to_use = str(dest)  
  
        if mode == "📁 Select From Blob":  
            file_to_use = st.session_state.file_path  
  
        # Preview + reset when new file selected  
        if file_to_use:  
            if st.session_state.file_path != file_to_use:  
                reset_run_dirs()  
                st.session_state.image_processed = False  
                st.session_state.final_answer = ""  
                st.session_state.final_reasoning = ""  
                st.session_state.latency_stats = {}  
  
            st.session_state.file_path = file_to_use  
  
            with st.expander("📂 Preview Image", expanded=True):  
                st.image(file_to_use, width=350)  
  
        st.markdown("### 💬 Ask Your Question")  
        user_query = st.text_area("Enter your question", placeholder="e.g. How many total products are there?")  
  
        if st.button("🚀 Analyze"):  
            if not st.session_state.file_path or not user_query:  
                st.warning("Please upload/select an image and enter a question.")  
                return  
  
            total_start = time.time()  
            timings: Dict[str, float] = {}  
  
            with st.spinner("Processing..."):  
                # Vision pipeline (only once per selected image)  
                if not st.session_state.image_processed:  
                    annotated_paths, row_counts, error, vision_timings = process_image_once(  
                        st.session_state.file_path,  
                        dirs,  
                    )  
                    timings.update(vision_timings)  
  
                    if error:  
                        st.error(error)  
                        return  
  
                    st.session_state.annotated_paths = annotated_paths  
                    st.session_state.row_counts = row_counts  
                    st.session_state.image_processed = True  
  
                # LLM chain  
                llm_start = time.time()  
                try:  
                    result = llm.run(  
                        user_query=user_query,  
                        image_paths=st.session_state.annotated_paths or [],  
                        clear_history=True,  
                    )  
                except Exception as e:  
                    st.error(f"LLM failed: {e}")  
                    return  
  
                timings["LLM processing"] = time.time() - llm_start  
                timings["Total end-to-end"] = time.time() - total_start  
  
                st.session_state.latency_stats = timings  
                st.session_state.final_answer = result.get("final_answer", "")  
                st.session_state.final_reasoning = result.get("reasoning", "")  
  
        # ================= RESULTS =================  
        if st.session_state.final_answer:  
            st.markdown("### 📝 Final Answer")  
            show_reasoning = st.toggle("🧠 Show Reasoning", value=False)  
  
            st.markdown(f"**📌 Answer:** {st.session_state.final_answer}")  
            if show_reasoning:  
                st.markdown(f"**🧠 Reasoning:** {st.session_state.final_reasoning}")  
  
            with st.expander("💬 Chat History"):  
                for idx, msg in enumerate(llm.manager.groupchat.messages):  
                    st.markdown(f"### {idx+1}: {msg.get('name')}")  
                    content = msg.get("content", "")  
                    try:  
                        st.json(json.loads(content))  
                    except Exception:  
                        st.code(content)  
  
            if st.session_state.latency_stats:  
                with st.expander("⏱️ Latency Breakdown"):  
                    for k, v in st.session_state.latency_stats.items():  
                        st.write(f"{k}: {v:.3f} sec")  
  
            if st.session_state.image_processed:  
                with st.expander("🖼️ Image Processing", expanded=False):  
                    st.markdown("### 1️⃣ Rows Summary")  
                    if dirs["SUMMARY_OUT"].exists():  
                        st.image(str(dirs["SUMMARY_OUT"]), width=450)  
  
                    st.markdown("### 2️⃣ Cropped Rows")  
                    cropped_files = sorted(dirs["ROW_DIR"].glob("*.png"))  
                    if cropped_files:  
                        cols = st.columns(min(4, len(cropped_files)))  
                        for i, p in enumerate(cropped_files):  
                            with cols[i % len(cols)]:  
                                st.image(str(p), use_container_width=True)  
  
                    st.markdown("### 3️⃣ Product Detection Rows")  
                    annotated_files = sorted(dirs["ANNOTATED_DIR"].glob("*.png"))  
                    if annotated_files:  
                        cols = st.columns(min(4, len(annotated_files)))  
                        for i, p in enumerate(annotated_files):  
                            with cols[i % len(cols)]:  
                                st.image(str(p), use_container_width=True)  
  
    # ================= RIGHT (Blob browser + Vector search) =================  
    if mode == "📁 Select From Blob" and right_col is not None:  
        with right_col:  
            tabs = st.tabs(["🗂️ Browse", "🔎 Semantic Search"])  
  
            # -------- Tab 1: Browse (existing) --------  
            # -------- Tab 1: Browse (no search box) --------  
            with tabs[0]:  
                st.markdown("### 🗂️ Browse Blob Images")  
            
                st.markdown("---")  
                cols_per_row = 4  
                rows = [blob_files[i : i + cols_per_row] for i in range(0, len(blob_files), cols_per_row)]  
            
                for row in rows:  
                    cols = st.columns(cols_per_row)  
                    for col, blob_name in zip(cols, row):  
                        with col:  
                            try:  
                                image_bytes = download_blob_bytes(container_client, blob_name)  
                            except Exception as e:  
                                st.caption(f"Error: {e}")  
                                continue  
            
                            if st.button("Select", key=f"blob_{_b64key(blob_name)}"):  
                                safe_name = sanitize_blob_name(blob_name)  
                                local_path = upload_dir / safe_name  
                                local_path.parent.mkdir(parents=True, exist_ok=True)  
            
                                with open(local_path, "wb") as f:  
                                    f.write(image_bytes)  
            
                                st.session_state.file_path = str(local_path)  
                                st.session_state.image_processed = False  
                                st.rerun()  
            
                            st.image(image_bytes, width=110)  
            # with tabs[0]:  
            #     #st.markdown("### 🔍 Search Blob Images (substring)")  
            #     search_query = st.text_input(" ", key="blob_substring_search")  
            #     filtered = blob_files  
            #     if search_query:  
            #         filtered = [f for f in blob_files if search_query.lower() in f.lower()]  
  
            #     st.markdown("---")  
            #     cols_per_row = 4  
            #     rows = [filtered[i : i + cols_per_row] for i in range(0, len(filtered), cols_per_row)]  
  
            #     for row in rows:  
            #         cols = st.columns(cols_per_row)  
            #         for col, blob_name in zip(cols, row):  
            #             with col:  
            #                 try:  
            #                     image_bytes = download_blob_bytes(container_client, blob_name)  
            #                 except Exception as e:  
            #                     st.caption(f"Error: {e}")  
            #                     continue  
  
            #                 if st.button("Select", key=f"blob_{_b64key(blob_name)}"):  
            #                     safe_name = sanitize_blob_name(blob_name)  
            #                     local_path = upload_dir / safe_name  
            #                     local_path.parent.mkdir(parents=True, exist_ok=True)  
  
            #                     with open(local_path, "wb") as f:  
            #                         f.write(image_bytes)  
  
            #                     st.session_state.file_path = str(local_path)  
            #                     st.session_state.image_processed = False  
            #                     st.rerun()  
  
            #                 st.image(image_bytes, width=110)  
  
            # -------- Tab 2: Vector Search (NEW) --------  
            with tabs[1]:  
                #st.markdown("### 🔎 Search by meaning (text → embeddings → vector search)")  
  
                q = st.text_input("Describe the image you want", key="vector_query_input")  
                top_k = st.selectbox("Top‑K", options=[3, 5, 10, 15, 20, 30, 50], index=1, key="vector_topk_select")  
  
                col_a, col_b = st.columns([1, 1])  
                with col_a:  
                    do_search = st.button("Search", key="vector_search_button")  
                with col_b:  
                    clear = st.button("Clear", key="vector_clear_button")  
  
                if clear:  
                    st.session_state.vector_results = []  
                    st.rerun()  
  
                if do_search:  
                    if not q.strip():  
                        st.warning("Enter a search query.")  
                    else:  
                        try:  
                            with st.spinner("Vector searching..."):  
                                st.session_state.vector_results = vector_search_blobs(q.strip(), int(top_k))  
                                st.session_state.vector_query_text = q.strip()  
                                st.session_state.vector_top_k = int(top_k)  
                        except Exception as e:  
                            st.error(f"Vector search failed: {e}")  
                            st.session_state.vector_results = []  
                results = st.session_state.vector_results or []  
                if results:  
                    st.markdown("---")  
                
                    cols_per_row = 4  
                    rows = [results[i : i + cols_per_row] for i in range(0, len(results), cols_per_row)]  
                
                    for row in rows:  
                        cols = st.columns(cols_per_row)  
                        for col, item in zip(cols, row):  
                            with col:  
                                blob_name = item.get("blob_name")  
                                cont = item.get("container") or s["AZURE_BLOB_CONTAINER"]  
                                if not blob_name:  
                                    continue  
                
                                try:  
                                    img_bytes = download_blob_bytes_any_container(blob_service, cont, blob_name)  
                                except Exception as e:  
                                    st.caption(f"Error: {e}")  
                                    continue  
                
                                if st.button("Select", key=f"vecsel_{_b64key(cont+'::'+blob_name)}"):  
                                    safe_name = sanitize_blob_name(blob_name)  
                                    local_path = upload_dir / safe_name  
                                    local_path.parent.mkdir(parents=True, exist_ok=True)  
                
                                    with open(local_path, "wb") as f:  
                                        f.write(img_bytes)  
                
                                    st.session_state.file_path = str(local_path)  
                                    st.session_state.image_processed = False  
                                    st.rerun()  
                
                                # No caption => no blob name/score shown  
                                st.image(img_bytes, width=110)  
                else:  
                    st.info("Run a vector search to see results here.")  
                # results = st.session_state.vector_results or []  
                # if results:  
                #     # (optional) keep this line if you want; it doesn't show image names/scores  
                #     # st.caption(f"Top {st.session_state.vector_top_k} results")  
                
                #     for i in range(0, len(results), 2):  
                #         cols = st.columns(2)  
                
                #         for j in range(2):  
                #             if i + j >= len(results):  
                #                 break  
                
                #             item = results[i + j]  
                #             blob_name = item.get("blob_name")  
                #             cont = item.get("container") or s["AZURE_BLOB_CONTAINER"]  
                #             if not blob_name:  
                #                 continue  
                
                #             try:  
                #                 img_bytes = download_blob_bytes_any_container(blob_service, cont, blob_name)  
                #             except Exception as e:  
                #                 with cols[j]:  
                #                     st.error(f"Failed to load an image: {e}")  
                #                 continue  
                
                #             with cols[j]:  
                #                 # No caption -> no name/score shown  
                #                 st.image(img_bytes, use_container_width=True)  
                
                #                 if st.button("Select", key=f"vecsel_{_b64key(cont+'::'+blob_name)}"):  
                #                     safe_name = sanitize_blob_name(blob_name)  
                #                     local_path = upload_dir / safe_name  
                #                     local_path.parent.mkdir(parents=True, exist_ok=True)  
                
                #                     with open(local_path, "wb") as f:  
                #                         f.write(img_bytes)  
                
                #                     st.session_state.file_path = str(local_path)  
                #                     st.session_state.image_processed = False  
                #                     st.rerun()  
                # else:  
                #     st.info("Run a vector search to see results here.")  
                # # results = st.session_state.vector_results or []  
                # if results:  
                #     st.caption(  
                #         f"Results for: '{st.session_state.vector_query_text}' (top {st.session_state.vector_top_k})"  
                #     )  
  
                #     for item in results:  
                #         blob_name = item.get("blob_name")  
                #         cont = item.get("container") or s["AZURE_BLOB_CONTAINER"]  
                #         score = item.get("score")  
  
                #         if not blob_name:  
                #             continue  
  
                #         # download small set (top_k) for preview  
                #         try:  
                #             img_bytes = download_blob_bytes_any_container(blob_service, cont, blob_name)  
                #         except Exception as e:  
                #             st.caption(f"Error loading {blob_name}: {e}")  
                #             continue  
  
                #         st.image(img_bytes, caption=f"{blob_name}\nscore={score:.4f}" if score else blob_name, width=200)  
  
                #         if st.button("Select", key=f"vecsel_{_b64key(cont+'::'+blob_name)}"):  
                #             safe_name = sanitize_blob_name(blob_name)  
                #             local_path = upload_dir / safe_name  
                #             local_path.parent.mkdir(parents=True, exist_ok=True)  
  
                #             with open(local_path, "wb") as f:  
                #                 f.write(img_bytes)  
  
                #             st.session_state.file_path = str(local_path)  
                #             st.session_state.image_processed = False  
                #             st.rerun()  
                # else:  
                #     st.info("Run a vector search to see results here.")  
  
  
if __name__ == "__main__":  
    main()  