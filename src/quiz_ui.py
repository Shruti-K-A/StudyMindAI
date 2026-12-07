
import streamlit as st

from src.quiz_engine import generate_quiz
from src.retrieval_engine import retrieve_chunks, build_context


def render_quiz(model):

    st.header("📝 StudyMind AI Quiz")

    st.caption(
        "Test your knowledge using your uploaded study materials."
    )

    if not st.session_state.get("chunks"):
        st.warning("Upload and process a PDF first.")
        return

    topic = st.text_input("Enter a quiz topic")

    count = st.selectbox(
        "Number of questions",
        [3, 5, 10],
        index=1
    )

    if st.button("Generate Quiz"):

        if not topic.strip():
            st.warning("Please enter a topic.")
            return

        st.session_state.quiz = []
        st.session_state.quiz_submitted = False

        for key in list(st.session_state.keys()):
            if key.startswith("quiz_answer_"):
                del st.session_state[key]

        with st.spinner("Retrieving evidence and generating quiz..."):

            try:

                results = retrieve_chunks(
                    topic,
                    model,
                    st.session_state.chunks,
                    st.session_state.embeddings,
                    top_k=8
                )

                if not results:
                    st.warning(
                        "No relevant study material found for this topic."
                    )
                    return

                context = build_context(results)

                questions = generate_quiz(
                    context,
                    topic,
                    count
                )

                if not questions:
                    st.warning(
                        "Could not generate valid questions "
                        "from the available study material."
                    )
                    return

                st.session_state.quiz = questions
                st.session_state.quiz_sources = results

                if len(questions) < count:
                    st.info(
                        f"Generated {len(questions)} valid questions "
                        f"out of {count} requested."
                    )

            except Exception as error:
                st.error(str(error))

    questions = st.session_state.get("quiz", [])

    if questions:

        st.divider()

        answers = []

        with st.form("quiz_form"):

            for i, q in enumerate(questions):

                st.markdown(
                    f"**{i + 1}. {q['question']}**"
                )

                answer = st.radio(
                    "Choose your answer",
                    q["options"],
                    index=None,
                    key=f"quiz_answer_{i}"
                )

                answers.append(answer)

            submitted = st.form_submit_button("Submit Quiz")

        if submitted:

            if any(answer is None for answer in answers):

                st.warning(
                    "Please answer all questions before submitting."
                )

                st.session_state.quiz_submitted = False

            else:

                st.session_state.quiz_submitted = True
                st.session_state.quiz_final_answers = answers.copy()

        if st.session_state.get("quiz_submitted"):

            final_answers = st.session_state.quiz_final_answers

            score = sum(
                answer == q["answer"]
                for answer, q in zip(final_answers, questions)
            )

            total = len(questions)

            st.divider()

            col1, col2 = st.columns(2)

            col1.metric(
                "Your Score",
                f"{score}/{total}"
            )

            col2.metric(
                "Accuracy",
                f"{score / total * 100:.1f}%"
            )

            st.progress(score / total)

            if score == total:
                st.success("Excellent! Perfect score!")
            elif score >= total / 2:
                st.info("Good effort! Keep practising.")
            else:
                st.warning("Revise the topic and try again.")

            st.subheader("Answer Review")

            for i, q in enumerate(questions):

                if final_answers[i] == q["answer"]:
                    st.success(f"Question {i + 1}: Correct")
                else:
                    st.error(f"Question {i + 1}: Incorrect")

                st.write("Your answer:", final_answers[i])
                st.write("Correct answer:", q["answer"])

                st.info(q["explanation"])

            with st.expander("View Retrieved Study Material"):

                for i, result in enumerate(
                    st.session_state.get("quiz_sources", []),
                    start=1
                ):

                    st.markdown(
                        f"**Source {i}: "
                        f"{result['document']} — "
                        f"Page {result['page']}**"
                    )

                    st.write(result["text"])
                    st.divider()

            st.caption(
                "AI-generated questions and explanations "
                "should be verified against the source material."
            )
