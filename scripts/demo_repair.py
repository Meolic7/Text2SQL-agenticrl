"""Replay a scripted SQL repair on the tiny SQLite fixture, without a model."""

from contextlib import closing
from pathlib import Path

from text2sql_rl.data.dataset import Sample
from text2sql_rl.env.executor import SQLiteExecutor
from text2sql_rl.env.parser import format_tool_call
from text2sql_rl.env.sql_env import SQLAgentEnv
from text2sql_rl.reward.execution import ExecutionMatcher


def main() -> None:
    sample = Sample(
        id="repair_2024",
        question="Which singer had the highest total concert revenue in 2024, and how much was it?",
        db_id="tiny",
        db_path=str(Path(__file__).resolve().parents[1] / "tests/fixtures/tiny.sqlite"),
        gold_sql=(
            "SELECT name, SUM(revenue) FROM singer JOIN concert USING (singer_id) "
            "WHERE year = 2024 GROUP BY singer_id ORDER BY SUM(revenue) DESC LIMIT 1"
        ),
    )
    print("Scripted SQL repair (CPU, no model)")
    print(sample.question)
    with closing(SQLiteExecutor()) as executor:
        env = SQLAgentEnv(executor)
        env.reset(sample)

        def call(tool: str, **args: str) -> str:
            step = env.step(format_tool_call(tool, args))
            print(f"\n{env.stats.num_turns}. {tool}({', '.join(args.values())})")
            text = "\n".join(m["content"] for m in step.observations)
            if text:
                print(text)
            return text

        draft = (
            "SELECT s.name, SUM(c.revenue) AS total FROM concert c "
            "JOIN singer s ON c.artist_id = s.singer_id WHERE c.year = 2024 "
            "GROUP BY s.singer_id, s.name ORDER BY total DESC LIMIT 1"
        )
        error = call("execute_sql", sql=draft)
        assert "no such column: c.artist_id" in error
        schema = call("describe_table", table="concert")
        assert "FOREIGN KEY (singer_id) REFERENCES singer(singer_id)" in schema
        fixed = draft.replace("c.artist_id", "c.singer_id")
        result = call("execute_sql", sql=fixed)
        assert result.splitlines()[-1] == "Alice | 200.5"
        call("submit_answer", sql=fixed)

        info = env.final_info()
        ex, detail = ExecutionMatcher(executor).match(sample.db_path, info["submitted_sql"], sample.gold_sql)
        assert info["submitted"] and info["num_turns"] == 4
        assert info["first_exec_error"] and info["num_sql_errors"] == 1
        assert ex, detail
        print(f"\nTurns: {info['num_turns']} | SQL errors: {info['num_sql_errors']} | EX: {int(ex)}")


if __name__ == "__main__":
    main()
