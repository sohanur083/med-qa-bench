from medqa_bench import Benchmark, load_dataset

# Load a sample
ds = load_dataset("medqa_usmle", n=3)
for row in ds:
    print(f"Q: {row['question'][:80]}... | correct: {row['correct']}")

# Dummy LLM that always picks option B
def my_llm(question, options):
    return "B"

bench = Benchmark(datasets=["medqa_usmle", "med_halt", "pubmedqa"])
result = bench.run(my_llm)
print()
print(result.summary())
result.to_html("medqa_report.html")
print("\nHTML report -> medqa_report.html")
