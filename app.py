import os

import chromadb
import streamlit as st
import torch
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer


APP_NAME = "ResearchVision AI"
APP_ICON = "🔬"


st.set_page_config(
    page_title=APP_NAME,
    page_icon=APP_ICON,
    layout="wide",
)
with st.sidebar:
    st.title("🤖 ResearchVision AI")

    st.markdown("---")
    st.subheader("📚 Features")

    st.write("🔍 Semantic Search")
    st.write("🤖 AI-Powered Answers")
    st.write("📄 Research Paper Summaries")
    st.write("📚 Source References")
    st.write("💬 Interactive Chat")

    st.markdown("---")
    st.subheader("👨‍🎓 Project")

    st.write("**MSc Artificial Intelligence**")
    st.write("University of East London")

    st.markdown("---")
    st.success("🟢 System Ready")

    st.markdown("---")

    if st.button("🗑 Clear Chat"):
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Hello! 👋 I am ResearchVision AI. "
                    "Ask me a question about your research papers."
                ),
            }
        ]
        st.rerun()

st.markdown(
    f"""
    <h1 style='text-align:center; color:#1E88E5;'>
        🔬 ResearchVision AI
    </h1>

    <h4 style='text-align:center; color:gray;'>
        AI-Powered Research Assistant for Academic Papers
    </h4>

    <hr>
    """,
    unsafe_allow_html=True,
)


device = "cuda" if torch.cuda.is_available() else "cpu"


@st.cache_resource
def load_text_model():
    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )


@st.cache_resource
def load_answer_model():
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"

    tokenizer = AutoTokenizer.from_pretrained(
        model_name
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name
    ).to(device)

    model.eval()

    return tokenizer, model

@st.cache_resource
def load_database():
    app_folder = os.path.dirname(
        os.path.abspath(__file__)
    )

    database_path = os.path.join(
        app_folder,
        "vector_db",
    )

    if not os.path.exists(database_path):
        raise RuntimeError(
            f"The vector database folder was not found: "
            f"{database_path}"
        )

    client = chromadb.PersistentClient(
        path=database_path
    )

    research_collection = client.get_or_create_collection(
        name="research_text"
    )

    uploaded_collection = client.get_or_create_collection(
        name="uploaded_pdf"
    )

    return (
        research_collection,
        uploaded_collection,
        database_path,
    )


def generate_answer(question, context):
    messages = [
        {
            "role": "system",
            "content": (
                "You are ResearchVision AI. "
                "Answer only using the supplied research information. "
                "Write 4 to 6 clear sentences in simple English. "
                "Explain what the topic is, how it works, and why it is useful. "
                "Paraphrase the research text and do not copy awkward phrases directly. "
                "Do not repeat the prompt or instructions."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Research information:\n{context}\n\n"
                f"Question:\n{question}"
            ),
        },
    ]

    formatted_prompt = answer_tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = answer_tokenizer(
        formatted_prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024,
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        output_ids = answer_model.generate(
            **inputs,
            max_new_tokens=300,
            do_sample=False,
            num_beams=2,
            pad_token_id=answer_tokenizer.eos_token_id,
        )

    generated_ids = output_ids[
        :,
        inputs["input_ids"].shape[1]:
    ]

    answer = answer_tokenizer.batch_decode(
        generated_ids,
        skip_special_tokens=True,
    )[0]

    return answer.strip()


try:
    text_embedding_model = load_text_model()

    answer_tokenizer, answer_model = (
        load_answer_model()
    )

    text_collection, uploaded_collection, database_path = (
        load_database()
    )

except Exception as error:
    st.error(
        "The AI system could not be loaded."
    )
    st.exception(error)
    st.stop()


if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! 👋 I am ResearchVision AI. "
                "I can search your academic papers, explain research concepts, "
                "summarize findings, and show the sources used for each answer. "
                "Ask me a question about your research papers."
            ),
        }
    ]


for message in st.session_state.messages:
    avatar = "🤖" if message["role"] == "assistant" else "👤"

    with st.chat_message(
        message["role"],
        avatar=avatar
    ):
        if message["role"] == "assistant":
            st.markdown(
                f"""
                <div style="
                    background-color:#f1f5f9;
                    padding:14px;
                    border-radius:14px;
                    margin-bottom:8px;
                ">
                    {message["content"]}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div style="
                    background-color:#dbeafe;
                    padding:14px;
                    border-radius:14px;
                    margin-bottom:8px;
                ">
                    {message["content"]}
                </div>
                """,
                unsafe_allow_html=True,
            )
st.markdown("---")

st.subheader("📂 Upload Research Papers")

uploaded_files = st.file_uploader(
    "Upload one or more PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

if st.session_state.get("use_uploaded_collection"):
    st.info(
        "Questions will search only the processed uploaded PDF(s): "
        + ", ".join(st.session_state.uploaded_filenames)
    )
else:
    st.info(
        "Questions will search the default research-paper database."
    )

if uploaded_files:
    uploaded_text = []

    for uploaded_file in uploaded_files:
        reader = PdfReader(uploaded_file)

        file_text = ""

        for page in reader.pages:
            page_text = page.extract_text()

            if page_text:
                file_text += page_text + "\n"

        uploaded_text.append(
            {
                "filename": uploaded_file.name,
                "text": file_text,
                "pages": len(reader.pages),
            }
        )

    st.success(
        f"{len(uploaded_files)} PDF(s) uploaded and read successfully!"
    )

    for document in uploaded_text:
        st.info(
            f"""
📑 PDF Information

📄 File Name:
{document['filename']}

📖 Total Pages:
{document['pages']}

📝 Characters Extracted:
{len(document['text'])}

🧠 Embedding Model:
all-MiniLM-L6-v2

🤖 LLM:
Qwen2.5-0.5B-Instruct

🗄 Database:
uploaded_pdf
"""
        )

    if st.button("Process uploaded PDFs"):
        with st.spinner(
            "Creating embeddings and saving to the database..."
        ):
            new_ids = []
            new_documents = []
            new_metadatas = []

            for document in uploaded_text:
                text = document["text"]
                filename = document["filename"]

                chunk_size = 800
                chunk_overlap = 100
                start = 0
                chunk_number = 0

                while start < len(text):
                    end = start + chunk_size
                    chunk = text[start:end].strip()

                    if chunk:
                        new_ids.append(
                            f"{filename}-{chunk_number}"
                        )

                        new_documents.append(chunk)

                        new_metadatas.append(
                            {
                                "source": filename,
                                "chunk": chunk_number,
                            }
                        )

                        chunk_number += 1

                    start += chunk_size - chunk_overlap

            if new_documents:
                embeddings = text_embedding_model.encode(
                    new_documents,
                    convert_to_numpy=True,
                ).tolist()

                existing_uploaded = uploaded_collection.get()
                existing_ids = existing_uploaded.get("ids", [])

                if existing_ids:
                    uploaded_collection.delete(
                        ids=existing_ids
                    )

                uploaded_collection.upsert(
                    ids=new_ids,
                    documents=new_documents,
                    metadatas=new_metadatas,
                    embeddings=embeddings,
                )

                st.session_state.use_uploaded_collection = True
                st.session_state.uploaded_filenames = [
                    document["filename"]
                    for document in uploaded_text
                ]

                st.success(
                    "✅ PDF Processing Completed Successfully!"
                )

                st.info(
                    f"""
📊 Processing Statistics

📄 PDFs Uploaded:
{len(uploaded_files)}

📚 Text Chunks Created:
{len(new_documents)}

🧠 Embeddings Generated:
{len(new_documents)}

🗄 Database:
uploaded_pdf
"""
                )
            else:
                st.warning(
                    "No readable text was found in the uploaded PDFs."
                )

if "use_uploaded_collection" not in st.session_state:
    st.session_state.use_uploaded_collection = False

if "uploaded_filenames" not in st.session_state:
    st.session_state.uploaded_filenames = []

if st.session_state.use_uploaded_collection:
    if st.button("📄 Summarize Uploaded PDF"):
        with st.spinner("Creating summary..."):
            uploaded_data = uploaded_collection.get(
                include=["documents"]
            )

            documents = uploaded_data.get(
                "documents",
                []
            )

            if documents:
                context = "\n\n".join(documents)
                context = context[:5000]

                summary = generate_answer(
                    "Summarize this uploaded PDF in exactly 5 clear sentences.",
                    context,
                )

                st.success(summary)
            else:
                st.warning(
                    "Please upload and process a PDF first."
                )

if st.session_state.use_uploaded_collection:
    if st.button("🔬 Analyze Research Paper"):
        with st.spinner("Analyzing the uploaded research paper..."):
            uploaded_data = uploaded_collection.get(
                include=["documents"]
            )

            documents = uploaded_data.get(
                "documents",
                []
            )

            if documents:
                analysis_context = "\n\n".join(documents)
                analysis_context = analysis_context[:6000]

                analysis_prompt = """
Analyze the uploaded research paper using only the supplied information.

Write the result with these exact headings:

🎯 Research Objective
🧪 Methodology
📊 Key Findings
⚠️ Limitations
🚀 Future Work
📝 Conclusion

Under each heading, write 1 to 3 clear sentences in simple English.
If a section is not available in the paper, write:
Not clearly stated in the uploaded paper.
"""

                paper_analysis = generate_answer(
                    analysis_prompt,
                    analysis_context,
                )

                st.markdown("## 📄 Research Paper Analysis")
                st.write(paper_analysis)
            else:
                st.warning(
                    "Please upload and process a PDF first."
                )

question = st.chat_input(
    "Ask a question about the research papers..."
)
if question:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user", avatar="👤"):
        st.write(question)

    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner(
            "Searching the research papers..."
        ):
            question_embedding = (
                text_embedding_model.encode(
                    [question],
                    convert_to_numpy=True,
                )[0].tolist()
            )

            active_collection = (
                uploaded_collection
                if st.session_state.use_uploaded_collection
                else text_collection
            )

            results = active_collection.query(
                query_embeddings=[
                    question_embedding
                ],
                n_results=5,
                include=[
                    "documents",
                    "metadatas",
                    "distances",
                ],
            )

            retrieved_texts = (
                results.get("documents", [[]])[0]
            )

            retrieved_metadata = (
                results.get("metadatas", [[]])[0]
            )

            if not retrieved_texts:
                final_answer = (
                    "I could not find enough information "
                    "in the research papers."
                )

            else:
                context = "\n\n".join(
                    retrieved_texts
                )

                context = context[:3000]

                final_answer = generate_answer(
                    question,
                    context,
                )

            st.success(final_answer)

            if retrieved_texts:
                with st.expander(
                    "View research sources"
                ):
                    for index, text in enumerate(
                        retrieved_texts,
                        start=1,
                    ):
                        metadata = (
                            retrieved_metadata[index - 1]
                            if index - 1
                            < len(retrieved_metadata)
                            else {}
                        )

                        source = metadata.get(
                            "source",
                            "Unknown research paper",
                        )

                        st.markdown(
                            f"**Source {index}: "
                            f"{source}**"
                        )

                        st.write(text)
                        st.divider()

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": final_answer,
        }
    )