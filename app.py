import os
from pathlib import Path
from dotenv import load_dotenv
import streamlit as st
from crewai import Agent, Crew, LLM, Process, Task
from crewai_tools import SerperDevTool

# Load .env from the app directory before initializing CrewAI / tools
ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

OUTPUT_FILE = Path(__file__).resolve().parent / "answers.txt"


def check_env_keys() -> list[str]:
    """Return any required API key names missing from environment variables."""
    required = ["OPENAI_API_KEY", "SERPER_API_KEY"]
    return [key for key in required if not os.getenv(key, "").strip()]


def run_support_crew(query: str, llm: LLM) -> tuple[str, str, str]:
    """Run the 3-agent sequential support crew and return (assistant_ans, web_ans, entry_summary)."""
    search_tool = SerperDevTool()

    assistant = Agent(
        role="Assistant",
        goal="Answer the user's customer support query directly and clearly using your own knowledge.",
        backstory=(
            "You are a knowledgeable customer support specialist who gives clear, accurate, "
            "and practical answers directly from your own expertise."
        ),
        llm=llm,
        verbose=True,
    )

    web_search_assistant = Agent(
        role="Web Search Assistant",
        goal="Search the web for the user's query and generate a helpful, accurate answer from the search results.",
        backstory=(
            "You are a thorough web research assistant who searches current information online "
            "and synthesizes reliable, up-to-date answers from search results."
        ),
        tools=[search_tool],
        llm=llm,
        verbose=True,
    )

    entry_agent = Agent(
        role="Entry Agent",
        goal=(
            f"Write the user's query, Answer 1 (Assistant), and Answer 2 (Web Search Assistant) "
            f"into {OUTPUT_FILE.name}, and return both answers clearly."
        ),
        backstory=(
            "You are a meticulous documentation and record-keeping specialist responsible for "
            "saving complete support responses to a text file and presenting both answers clearly."
        ),
        llm=llm,
        verbose=True,
    )

    assistant_task = Task(
        description=(
            f"Answer the following customer support query directly from your own knowledge:\n\n"
            f"Query: {query}"
        ),
        expected_output="A clear, direct customer support answer based on your own knowledge.",
        agent=assistant,
    )

    web_search_task = Task(
        description=(
            f"Search the web for the following customer support query and provide a well-grounded "
            f"answer based on the search results:\n\n"
            f"Query: {query}"
        ),
        expected_output="A clear, accurate customer support answer informed by web search results.",
        agent=web_search_assistant,
    )

    entry_task = Task(
        description=(
            f"Take the user's query and both answers produced by the previous tasks:\n"
            f"- User Query: {query}\n"
            f"- Answer 1 (Assistant): use the output from the Assistant task\n"
            f"- Answer 2 (Web Search Assistant): use the output from the Web Search Assistant task\n\n"
            f"Save all three items cleanly to the file '{OUTPUT_FILE.name}' "
            f"(with clear sections for Query, Answer 1 - Assistant, and Answer 2 - Web Search Assistant), "
            f"and return both answers in your final response."
        ),
        expected_output=(
            f"Confirmation that '{OUTPUT_FILE.name}' was updated with the query and both answers, "
            f"followed by the complete text of Answer 1 (Assistant) and Answer 2 (Web Search Assistant)."
        ),
        agent=entry_agent,
        context=[assistant_task, web_search_task],
    )

    crew = Crew(
        agents=[assistant, web_search_assistant, entry_agent],
        tasks=[assistant_task, web_search_task, entry_task],
        process=Process.sequential,
        verbose=True,
    )

    crew.kickoff()

    assistant_answer = (
        assistant_task.output.raw.strip()
        if assistant_task.output and assistant_task.output.raw
        else ""
    )
    web_answer = (
        web_search_task.output.raw.strip()
        if web_search_task.output and web_search_task.output.raw
        else ""
    )

    entry_summary = entry_task.output.raw.strip() if entry_task.output and entry_task.output.raw else ""
    formatted_record = (
        f"Query: {query}\n\n"
        f"Answer 1 (Assistant):\n{assistant_answer}\n\n"
        f"Answer 2 (Web Search Assistant):\n{web_answer}\n"
        f"{'=' * 60}\n"
    )
    with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
        f.write(formatted_record)

    return assistant_answer, web_answer, entry_summary


def main() -> None:
    st.set_page_config(page_title="Multi-Agent Customer Support", page_icon="💬", layout="wide")
    st.title("Multi-Agent Customer Support Crew")
    st.caption(
        "Sequential CrewAI pipeline: Assistant → Web Search Assistant → Entry Agent (saves to answers.txt)"
    )

    missing_keys = check_env_keys()
    if missing_keys:
        st.error(
            f"Missing required environment variable(s): **{', '.join(missing_keys)}**. "
            f"Set them in your environment or `.env` file before running queries."
        )

    model_name = os.getenv("MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
    llm = LLM(model=model_name)

    query = st.text_input(
        "Enter your support query or task:",
        placeholder="e.g., How do I reset my password?",
    )

    if st.button("Submit Query", type="primary", disabled=bool(missing_keys)):
        cleaned_query = query.strip()
        if not cleaned_query:
            st.warning("Please enter a query or task before submitting.")
            return

        with st.spinner(f"Running crew with `{model_name}`..."):
            assistant_answer, web_answer, _ = run_support_crew(cleaned_query, llm)

        st.success(f"Saved query and both answers to `{OUTPUT_FILE.name}`.")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("1. Assistant Answer (Direct Knowledge)")
            st.write(assistant_answer)

        with col2:
            st.subheader("2. Web Search Assistant Answer (Web Results)")
            st.write(web_answer)

        if OUTPUT_FILE.exists():
            with st.expander(f"View saved `{OUTPUT_FILE.name}`"):
                st.text(OUTPUT_FILE.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()