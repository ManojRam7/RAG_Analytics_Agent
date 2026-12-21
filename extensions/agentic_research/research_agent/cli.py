"""Run the demonstration. Optional model-assisted planning is explicit opt-in."""
import argparse
import json
from .agent import Plan, run

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--role", choices=["analyst","researcher"], default="analyst")
    parser.add_argument("--llm-model", help="Optional OpenAI model name; requires langchain-openai and OPENAI_API_KEY; synthetic questions only.")
    args = parser.parse_args()
    planner = None
    if args.llm_model:
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(model=args.llm_model, temperature=0).with_structured_output(Plan)
        def planner(q):
            return llm.invoke("Classify the intent for synthetic commodity research. Choose documents, warehouse, both, or abstain. Do not invent a commodity. Question: " + q)
    result = run(args.question, args.role, planner)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
