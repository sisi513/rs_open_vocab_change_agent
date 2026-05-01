import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from agent.change_agent import RemoteSensingChangeAgent

def parse_args():
    parser = argparse.ArgumentParser(description="Run Remote Sensing Open-Vocabulary Change Agent")
    parser.add_argument("--before", type=str, default="data/sample/t1.png", help="Path to before image")
    parser.add_argument("--after", type=str, default="data/sample/t2.png", help="Path to after image")
    parser.add_argument("--output", type=str, default="outputs/demo_result", help="Output directory")
    parser.add_argument("--config", type=str, default="configs/default_config.yaml", help="Config path")
    return parser.parse_args()

def main():
    args = parse_args()
    agent = RemoteSensingChangeAgent(config_path=args.config)
    result = agent.run(args.before, args.after, args.output)
    print("\n" + result["summary"]["report"])
    print(f"\n结果文件已保存到：{args.output}")

if __name__ == "__main__":
    main()
