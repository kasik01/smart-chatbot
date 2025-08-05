from langchain.memory import ConversationBufferMemory, ConversationSummaryBufferMemory
from langchain_openai import ChatOpenAI
from langchain_deepseek import ChatDeepSeek
import streamlit as st

def create_memory(model_name="gpt-3.5-turbo", memory_max_token=None):
    """Creates a ConversationSummaryBufferMemory for gpt-3.5-turbo and DeepSeek, else ConversationBufferMemory."""
    if model_name == "gpt-3.5-turbo" or model_name in ["deepseek-chat", "deepseek-reasoner"]:
        if memory_max_token is None:
            memory_max_token = 1024
        memory = ConversationSummaryBufferMemory(
            max_token_limit=memory_max_token,
            llm=ChatDeepSeek(
                model_name="gpt-3.5-turbo" if model_name == "gpt-3.5-turbo" else "deepseek-chat",
                openai_api_key=st.session_state.openai_api_key if model_name == "gpt-3.5-turbo" else st.session_state.deepseek_api_key,
                openai_api_base="https://api.deepseek.com/v1" if model_name in ["deepseek-chat", "deepseek-reasoner"] else None,
                temperature=0.1,
            ),
            return_messages=True,
            memory_key="chat_history",
            output_key="answer",
            input_key="question",
        )
    else:
        memory = ConversationBufferMemory(
            return_messages=True,
            memory_key="chat_history",
            output_key="answer",
            input_key="question",
        )
    return memory