"""Print all eight required demonstration scenarios with evidence."""
from campus_agent import run_all_scenarios

if __name__ == "__main__":
    for item in run_all_scenarios():
        print(f"\n{'=' * 72}\n{item['scenario']}\n{'=' * 72}")
        print(f"Question : {item['question']}")
        print(f"Answer   : {item['answer']}")
        print(f"Turns    : {item['turn_count']}   Status: {item['status']}")
        for trace in item["tool_trace"]:
            print(f"  tool={trace['tool']} args={trace['args']} status={trace['status']}")
