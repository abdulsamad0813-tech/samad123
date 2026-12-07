import groq
import streamlit as st

# ---- Settings you can change ----
APP_TITLE = "AI Chat Assistant"
MODEL = "openai/gpt-oss-20b"  # for stronger answers: "openai/gpt-oss-120b"
SYSTEM_PROMPT = "You are a helpful, friendly assistant. Keep answers clear and concise."
MAX_HISTORY = 10  # recent messages sent to the model, to stay within free limits

st.set_page_config(page_title=APP_TITLE, page_icon="💬")
st.title(APP_TITLE)

# The API key comes from Streamlit secrets, never from the code
try:
    api_key = st.secrets["GROQ_API_KEY"]
except (KeyError, FileNotFoundError):
    st.error("GROQ_API_KEY is missing. Add it in your Streamlit app's Secrets settings.")
    st.stop()

client = groq.Groq(api_key=api_key)

if "messages" not in st.session_state:
    st.session_state.messages = []

if st.sidebar.button("Clear chat"):
    st.session_state.messages = []

# Show the conversation so far
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


def stream_reply(messages):
    """Yield the model's answer piece by piece."""
    stream = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}] + messages,
        stream=True,
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


if prompt := st.chat_input("Type your message..."):
    with st.chat_message("user"):
        st.markdown(prompt)

    user_message = {"role": "user", "content": prompt}
    history = (st.session_state.messages + [user_message])[-MAX_HISTORY:]

    with st.chat_message("assistant"):
        try:
            reply = st.write_stream(stream_reply(history))
        except groq.AuthenticationError:
            st.error("Your Groq API key is invalid. Check it in Streamlit Secrets.")
        except groq.RateLimitError:
            st.error("The free usage limit was reached. Please wait and try again.")
        except groq.NotFoundError:
            st.error(f"The model '{MODEL}' is not available. Change MODEL in app.py.")
        except groq.APIError:
            st.error("Could not get a reply from Groq. Please try again.")
        else:
            if reply:
                st.session_state.messages += [
                    user_message,
                    {"role": "assistant", "content": reply},
                ]
            else:
                st.warning("The model returned an empty reply. Please try again.")
