import streamlit as st
import pandas as pd
from ngram_model import NGramModel

st.set_page_config(page_title="Predictive Text Generator", page_icon="🧠", layout="centered")

# Avoid caching the model across parameter changes; we rebuild per run

def get_model(n: int, laplace_k: float):
    return NGramModel(n=n, laplace_k=laplace_k)

st.title("🧠 Predictive Text Generator")

with st.sidebar:
    st.header("Settings")
    n = st.slider("N-gram order", min_value=2, max_value=4, value=3)
    laplace_k = st.number_input("Laplace smoothing k", min_value=0.0, value=1.0, step=0.1)
    top_k = st.slider("Top-K suggestions", min_value=1, max_value=10, value=5)
    st.subheader("Model Persistence")
    col1, col2 = st.columns(2)
    with col1:
        save_path = st.text_input("Save model to (JSON path)", "model.json")
    with col2:
        load_path = st.text_input("Load model from (JSON path)", "model.json")
    cols = st.columns(2)
    with cols[0]:
        if st.button("Save Model"):
            try:
                model.save_model(save_path)
                st.success(f"Saved model to {save_path}")
            except Exception as e:
                st.error(f"Failed to save: {e}")
    with cols[1]:
        if st.button("Load Model"):
            try:
                model.load_model(load_path)
                st.success(f"Loaded model from {load_path}")
            except Exception as e:
                st.error(f"Failed to load: {e}")

    model = get_model(n, laplace_k)

    st.subheader("Corpus")
    uploaded = st.file_uploader("Upload plain text (.txt) corpus", type=["txt"])
    if uploaded is not None:
        text = uploaded.read().decode("utf-8", errors="ignore")
        model.fit([text])
        st.success("Corpus ingested!")

    st.subheader("User Dictionary Boosts")
    st.caption("Increase likelihood of preferred words globally or for specific contexts.")
    with st.expander("Add Global Boost"):
        gw = st.text_input("Word")
        gv = st.number_input("Boost value", value=1.0, step=0.5)
        if st.button("Add Global Boost") and gw:
            model.update_user_dict(global_boosts={gw: gv})
            st.success(f"Boosted '{gw}' globally by {gv}")

    with st.expander("Add Context Boost"):
        ctx = st.text_input("Context (e.g., 'i am going to')")
        cw = st.text_input("Word to boost in this context")
        cv = st.number_input("Boost value for context", value=1.0, step=0.5, key="cv")
        if st.button("Add Context Boost") and ctx and cw:
            model.update_user_dict(context_boosts={ctx: {cw: cv}})
            st.success(f"Boosted '{cw}' in context '{ctx}' by {cv}")

st.markdown("---")

st.subheader("Try it out!")
user_text_default = "I am going to"
user_text = st.text_input("Type your text:", user_text_default)

if user_text:
    suggestions = model.suggest_from_text_interpolated(user_text, top_k=top_k)
    if suggestions:
        df = pd.DataFrame(suggestions, columns=["Word", "Score"])
        st.write("Suggestions:")
        st.dataframe(df, use_container_width=True)
        st.write("Compose:")
        cols = st.columns(min(len(suggestions), 5))
        for i, (w, _) in enumerate(suggestions[:5]):
            if cols[i].button(w, key=f"btn_{w}_{i}"):
                st.session_state['typed_text'] = user_text + " " + w
                st.experimental_rerun()
        if 'typed_text' in st.session_state:
            st.text_input("Composed text:", st.session_state['typed_text'], key="composed_text")
    else:
        st.info("No suggestions yet. Upload a corpus or add boosts.")
else:
    st.info("Enter some text to get suggestions.")