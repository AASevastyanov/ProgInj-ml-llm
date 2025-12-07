from transformers import pipeline

LLM_MODELS_FOR_CHECK = [
    "sshleifer/tiny-gpt2",
    "distilgpt2",
]

TEST_PROMPTS = [
    "2+2=",
    "Назови столицу Франции.",
    "Перечисли три принципа ООП.",
    "Сколько секунд в одном часе?",
]


def main():
    for name in LLM_MODELS_FOR_CHECK:
        print("=" * 40)
        print("model:", name)
        gen = pipeline("text-generation", model=name)
        for p in TEST_PROMPTS:
            out = gen(p, max_new_tokens=32, do_sample=True, temperature=0.7)
            text = out[0]["generated_text"]
            print()
            print("prompt:", repr(p))
            print("answer:", repr(text))


if __name__ == "__main__":
    main()
