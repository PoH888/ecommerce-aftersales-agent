"""
同一订单的不同问法.
"""

import subprocess
import sys


# 用三种表达查询同一笔订单，观察模型的工具选择。
QUESTIONS = (
    "order_a_001 这单现在是什么状态？",
    "想确认一下，order_a_001 这单送到了吗？",
    "帮我查一下订单状态，订单号是 order_a_001。",
)

def main() -> int:
    """通过项目命令行入口运行同一订单的三种问法。

    Returns:
        三次查询命令均正常结束时返回 0。
        子进程启动失败时返回 1，查询命令失败时返回该命令的退出码。
    """
    for question in QUESTIONS:
        # 先显示本条问题，方便对应随后输出的答复和记录路径。
        print(f"\n问题：{question}", flush=True)
        
        # 为本条问题启动独立的一轮。用 UTF-8 传入问题，以换行结束输入。
        try: # 启动一个新的 Python 进程，运行 scripts.run_agent 模块，并将 question 作为用户输入传递给它。
            result = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", "-m", "scripts.run_agent"],
                input=f"{question}\n",
                encoding="utf-8",
                check=False,
            )
        except OSError:
            # CLI 无法启动时提示错误，结束本组查询。
            print("无法启动订单查询命令。", file=sys.stderr)
            return 1
                
            # 检查本条查询的退出码。运行失败时保留原退出码并停止。
        if result.returncode != 0:
            return result.returncode
                
            
    # 三条查询命令均已正常结束，可以逐条核对记录和答复。
    return 0
    

if __name__ == "__main__":
    raise SystemExit(main())