import dspy


dspy.settings.configure(lm=dspy.LM("openai/gpt-5-nano"))


class MySignature(dspy.Signature):
    """My custom signature for predicting answers to questions."""

    question: str = dspy.InputField()
    history: dspy.History = dspy.InputField()
    answer: str = dspy.OutputField()


predict = dspy.Predict(MySignature)
outputs = predict(question="What is the capital of France?")
history = dspy.History(
    messages=[{"question": "What is the capital of France?", **outputs}]
)
outputs_with_history = predict(question="Are you sure?", history=history)
print(outputs_with_history)
