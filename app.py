import streamlit as st
import tkinter as tk
from tkinter import filedialog
from config.config import list_LLM_providers, dict_welcome_message, list_retriever_types, LOCAL_VECTOR_STORE_DIR
from utils.document_loader import langchain_document_loader, split_documents_to_chunks
from utils.embeddings import select_embeddings_model
from utils.file_utils import delete_temp_files, save_uploaded_files
from retrievers.retriever import create_retriever
from chains.conversational import create_ConversationalRetrievalChain
from langchain_community.vectorstores import Chroma

st.set_page_config(page_title="Smart Chatbot")
st.title("🤖 RAG chatbot")

# Initialize session state
if "openai_api_key" not in st.session_state:
    st.session_state.openai_api_key = ""
if "google_api_key" not in st.session_state:
    st.session_state.google_api_key = ""
if "cohere_api_key" not in st.session_state:
    st.session_state.cohere_api_key = ""
if "hf_api_key" not in st.session_state:
    st.session_state.hf_api_key = ""
if "deepseek_api_key" not in st.session_state:
    st.session_state.deepseek_api_key = ""
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": dict_welcome_message["english"]}
    ]

def expander_model_parameters(
    LLM_provider="OpenAI",
    text_input_API_key="OpenAI API Key - [Get an API key](https://platform.openai.com/account/api-keys)",
    list_models=["gpt-3.5-turbo-0125", "gpt-3.5-turbo", "gpt-4-turbo-preview"],
):
    """Add API key input and model/parameters expander."""
    st.session_state.LLM_provider = LLM_provider

    if LLM_provider == "OpenAI":
        st.session_state.openai_api_key = st.text_input(
            text_input_API_key,
            type="password",
            placeholder="insert your API key",
        )
        st.session_state.google_api_key = ""
        st.session_state.hf_api_key = ""
        st.session_state.deepseek_api_key = ""
    elif LLM_provider == "Google":
        st.session_state.google_api_key = st.text_input(
            text_input_API_key,
            type="password",
            placeholder="insert your API key",
        )
        st.session_state.openai_api_key = ""
        st.session_state.hf_api_key = ""
        st.session_state.deepseek_api_key = ""
    elif LLM_provider == "HuggingFace":
        st.session_state.hf_api_key = st.text_input(
            text_input_API_key,
            type="password",
            placeholder="insert your API key",
        )
        st.session_state.openai_api_key = ""
        st.session_state.google_api_key = ""
        st.session_state.deepseek_api_key = ""
    elif LLM_provider == "DeepSeek":
        st.session_state.deepseek_api_key = st.text_input(
            text_input_API_key,
            type="password",
            placeholder="insert your API key",
        )
        st.session_state.openai_api_key = ""
        st.session_state.google_api_key = ""
        st.session_state.hf_api_key = ""
    else:
        raise ValueError("Invalid LLM provider")

    with st.expander("**Models and parameters**"):
        if LLM_provider == "DeepSeek":
            list_models = ["deepseek-chat", "deepseek-reasoner"]
        st.session_state.selected_model = st.selectbox(
            f"Choose {LLM_provider} model", list_models
        )
        st.session_state.temperature = st.slider(
            "temperature",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.1,
        )
        st.session_state.top_p = st.slider(
            "top_p",
            min_value=0.0,
            max_value=1.0,
            value=0.95,
            step=0.05,
        )

def sidebar_and_documentChooser():
    """Create sidebar and tabbed pane for vectorstore creation/selection."""
    with st.sidebar:
        st.caption(
            "🚀 A retrieval augmented generation chatbot powered by 🔗 Langchain, Cohere, OpenAI, Google Generative AI, HuggingFace, and DeepSeek"
        )
        st.write("")

        llm_chooser = st.radio(
            "Select provider",
            list_LLM_providers,
            captions=[
                "[OpenAI pricing page](https://openai.com/pricing)",
                "Rate limit: 60 requests per minute.",
                "**Free access.**",
                "[DeepSeek API Key](https://platform.deepseek.com/api_keys)",
            ],
        )

        st.divider()
        if llm_chooser == list_LLM_providers[0]:
            expander_model_parameters(
                LLM_provider="OpenAI",
                text_input_API_key="OpenAI API Key - [Get an API key](https://platform.openai.com/account/api-keys)",
                list_models=[
                    "gpt-3.5-turbo-0125",
                    "gpt-3.5-turbo",
                    "gpt-4-turbo-preview",
                ],
            )
        elif llm_chooser == list_LLM_providers[1]:
            expander_model_parameters(
                LLM_provider="Google",
                text_input_API_key="Google API Key - [Get an API key](https://makersuite.google.com/app/apikey)",
                list_models=["gemini-pro"],
            )
        elif llm_chooser == list_LLM_providers[2]:
            expander_model_parameters(
                LLM_provider="HuggingFace",
                text_input_API_key="HuggingFace API key - [Get an API key](https://huggingface.co/settings/tokens)",
                list_models=["mistralai/Mistral-7B-Instruct-v0.2"],
            )
        elif llm_chooser == list_LLM_providers[3]:
            expander_model_parameters(
                LLM_provider="DeepSeek",
                text_input_API_key="DeepSeek API Key - [Get an API key](https://platform.deepseek.com/api_keys)",
                list_models=["deepseek-chat", "deepseek-reasoner"],
            )

        st.write("")
        st.session_state.assistant_language = st.selectbox(
            f"Assistant language", list(dict_welcome_message.keys())
        )

        st.divider()
        st.subheader("Retrievers")
        retrievers = list_retriever_types
        if st.session_state.selected_model == "gpt-3.5-turbo":
            retrievers = list_retriever_types[:-1]
        st.session_state.retriever_type = st.selectbox(
            f"Select retriever type", retrievers
        )
        st.write("")
        if st.session_state.retriever_type == list_retriever_types[0]:
            st.session_state.cohere_api_key = st.text_input(
                "Cohere API Key - [Get an API key](https://dashboard.cohere.com/api-keys)",
                type="password",
                placeholder="insert your API key",
            )

        st.write("\n\n")
        st.write(
            f"ℹ _Your {st.session_state.LLM_provider} API key, '{st.session_state.selected_model}' parameters, \
            and {st.session_state.retriever_type} are only considered when loading or creating a vectorstore._"
        )

    tab_new_vectorstore, tab_open_vectorstore = st.tabs(
        ["Create a new Vectorstore", "Open a saved Vectorstore"]
    )
    with tab_new_vectorstore:
        st.session_state.uploaded_file_list = st.file_uploader(
            label="**Select documents**",
            accept_multiple_files=True,
            type=(["pdf", "txt", "docx", "csv"]),
        )
        st.session_state.vector_store_name = st.text_input(
            label="**Documents will be loaded, embedded and ingested into a vectorstore (Chroma dB). Please provide a valid dB name.**",
            placeholder="Vectorstore name",
        )
        st.button("Create Vectorstore", on_click=chain_RAG_blocks)
        try:
            if st.session_state.error_message != "":
                st.warning(st.session_state.error_message)
        except:
            pass

    with tab_open_vectorstore:
        st.write("Please select a Vectorstore:")
        clicked = st.button("Vectorstore chooser")
        root = tk.Tk()
        root.withdraw()
        root.wm_attributes("-topmost", 1)

        st.session_state.selected_vectorstore_name = ""

        if clicked:
            error_messages = []
            if (
                not st.session_state.openai_api_key
                and not st.session_state.google_api_key
                and not st.session_state.hf_api_key
                and not st.session_state.deepseek_api_key
            ):
                error_messages.append(
                    f"insert your {st.session_state.LLM_provider} API key"
                )
            if (
                st.session_state.retriever_type == list_retriever_types[0]
                and not st.session_state.cohere_api_key
            ):
                error_messages.append(f"insert your Cohere API key")

            if len(error_messages) == 1:
                st.session_state.error_message = "Please " + error_messages[0] + "."
                st.warning(st.session_state.error_message)
            elif len(error_messages) > 1:
                st.session_state.error_message = (
                    "Please "
                    + ", ".join(error_messages[:-1])
                    + ", and "
                    + error_messages[-1]
                    + "."
                )
                st.warning(st.session_state.error_message)
            else:
                selected_vectorstore_path = filedialog.askdirectory(master=root)
                if selected_vectorstore_path == "":
                    st.info("Please select a valid path.")
                else:
                    with st.spinner("Loading vectorstore..."):
                        st.session_state.selected_vectorstore_name = (
                            selected_vectorstore_path.split("/")[-1]
                        )
                        try:
                            embeddings = select_embeddings_model()
                            st.session_state.vector_store = Chroma(
                                embedding_function=embeddings,
                                persist_directory=selected_vectorstore_path,
                            )
                            st.session_state.retriever = create_retriever(
                                vector_store=st.session_state.vector_store,
                                embeddings=embeddings,
                                retriever_type=st.session_state.retriever_type,
                                base_retriever_search_type="similarity",
                                base_retriever_k=16,
                                compression_retriever_k=20,
                                cohere_api_key=st.session_state.cohere_api_key,
                                cohere_model="rerank-multilingual-v2.0",
                                cohere_top_n=10,
                            )
                            (
                                st.session_state.chain,
                                st.session_state.memory,
                            ) = create_ConversationalRetrievalChain(
                                retriever=st.session_state.retriever,
                                chain_type="stuff",
                                language=st.session_state.assistant_language,
                            )
                            clear_chat_history()
                            st.info(
                                f"**{st.session_state.selected_vectorstore_name}** is loaded successfully."
                            )
                        except Exception as e:
                            st.error(e)

def chain_RAG_blocks():
    """Orchestrate the RAG pipeline."""
    with st.spinner("Creating vectorstore..."):
        error_messages = []
        if (
            not st.session_state.openai_api_key
            and not st.session_state.google_api_key
            and not st.session_state.hf_api_key
            and not st.session_state.deepseek_api_key
        ):
            error_messages.append(
                f"insert your {st.session_state.LLM_provider} API key"
            )
        if (
            st.session_state.retriever_type == list_retriever_types[0]
            and not st.session_state.cohere_api_key
        ):
            error_messages.append(f"insert your Cohere API key")
        if not st.session_state.uploaded_file_list:
            error_messages.append("select documents to upload")
        if st.session_state.vector_store_name == "":
            error_messages.append("provide a Vectorstore name")

        if len(error_messages) == 1:
            st.session_state.error_message = "Please " + error_messages[0] + "."
        elif len(error_messages) > 1:
            st.session_state.error_message = (
                "Please "
                + ", ".join(error_messages[:-1])
                + ", and "
                + error_messages[-1]
                + "."
            )
        else:
            st.session_state.error_message = ""
            try:
                delete_temp_files()
                error_message = save_uploaded_files(st.session_state.uploaded_file_list)
                if error_message:
                    st.warning(f"Errors: {error_message}")
                documents = langchain_document_loader()
                chunks = split_documents_to_chunks(documents)
                embeddings = select_embeddings_model()
                persist_directory = (
                    LOCAL_VECTOR_STORE_DIR.as_posix()
                    + "/"
                    + st.session_state.vector_store_name
                )
                st.session_state.vector_store = Chroma.from_documents(
                    documents=chunks,
                    embedding=embeddings,
                    persist_directory=persist_directory,
                )
                st.info(
                    f"Vectorstore **{st.session_state.vector_store_name}** is created successfully."
                )
                st.session_state.retriever = create_retriever(
                    vector_store=st.session_state.vector_store,
                    embeddings=embeddings,
                    retriever_type=st.session_state.retriever_type,
                    base_retriever_search_type="similarity",
                    base_retriever_k=16,
                    compression_retriever_k=20,
                    cohere_api_key=st.session_state.cohere_api_key,
                    cohere_model="rerank-multilingual-v2.0",
                    cohere_top_n=10,
                )
                (
                    st.session_state.chain,
                    st.session_state.memory,
                ) = create_ConversationalRetrievalChain(
                    retriever=st.session_state.retriever,
                    chain_type="stuff",
                    language=st.session_state.assistant_language,
                )
                clear_chat_history()
            except Exception as e:
                st.error(f"An error occurred: {e}")

def clear_chat_history():
    """Clear chat history and memory."""
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": dict_welcome_message[st.session_state.assistant_language],
        }
    ]
    try:
        st.session_state.memory.clear()
    except:
        pass

def get_response_from_LLM(prompt):
    """Invoke the LLM and display response with source documents."""
    try:
        response = st.session_state.chain.invoke({"question": prompt})
        answer = response["answer"]
        if st.session_state.LLM_provider == "HuggingFace":
            answer = answer[answer.find("\nAnswer: ") + len("\nAnswer: ") :]

        st.session_state.messages.append({"role": "user", "content": prompt})
        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.chat_message("user").write(prompt)
        with st.chat_message("assistant"):
            st.markdown(answer)
            with st.expander("**Source documents**"):
                documents_content = ""
                for document in response["source_documents"]:
                    try:
                        page = " (Page: " + str(document.metadata["page"]) + ")"
                    except:
                        page = ""
                    documents_content += (
                        "**Source: "
                        + str(document.metadata["source"])
                        + page
                        + "**\n\n"
                    )
                    documents_content += document.page_content + "\n\n\n"
                st.markdown(documents_content)
    except Exception as e:
        st.warning(e)

def chatbot():
    """Main chatbot function."""
    sidebar_and_documentChooser()
    st.divider()
    col1, col2 = st.columns([7, 3])
    with col1:
        st.subheader("Chat with your data")
    with col2:
        st.button("Clear Chat History", on_click=clear_chat_history)

    for msg in st.session_state.messages:
        st.chat_message(msg["role"]).write(msg["content"])

    if prompt := st.chat_input():
        if (
            not st.session_state.openai_api_key
            and not st.session_state.google_api_key
            and not st.session_state.hf_api_key
            and not st.session_state.deepseek_api_key
        ):
            st.info(
                f"Please insert your {st.session_state.LLM_provider} API key to continue."
            )
            st.stop()
        with st.spinner("Running..."):
            get_response_from_LLM(prompt=prompt)

if __name__ == "__main__":
    chatbot()