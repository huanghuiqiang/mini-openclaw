# Mini-OpenClaw 架构设计与实施计划 (Implementation Plan)

## 1. 项目愿景与架构概览

本计划旨在从零实现一个极简版的个人数字网关助理 **OpenClaw-Mini**。我们将剥离企业级复杂性，保留 Agent 的四大核心要素，以跑通“接收消息 -> 环境感知/思考 -> 决策执行工具 -> 结果反馈”的全自动循环为最终目标。

### 1.1 核心架构 (The 4 Pillars)
1. **Listener & Dispatcher (网关入口)**：轮询消息接收器（基于微信/Telegram/CLI）。
2. **Memory System (状态与记忆)**：JSON 格式的本地短期滑动窗口（Sliding Window）。
3. **The Brain (AI 决策大脑)**：基于 LLM 与 Function Calling 能力的死循环引擎。
4. **Tool Box (外置装甲/执行器)**：包含文件操作、网络爬取、本地脚本执行等 Python/Node 原子方法。

*进阶赋能模块：*
- **Heartbeat Engine (心跳引擎)**：定时唤醒器，实现主动式触发（而非纯被动响应）。

## 2. 技术栈选型

- **语言**：Python 3.10+ (因其生态在 AI 工具库上的绝对优势)。
- **核心大脑**：OpenAI API (或本地的 Ollama/vLLM) + 强 Function Calling 支持的模型（如 `gpt-4o-mini`, `DeepSeek-V2`）。
- **调度/应用框架**：**LangGraph** 或手动编写纯 Python 的 `while True` 事件循环（为了更好地控制理解）。
- **持久化**：原生 `sqlite3` 或本地 `.jsonl` 追加写入保存对话上下文。

## 3. 实施步骤与代码片段 (Steps & Code Snippets)

### 第一阶段：构建工具箱 (Tools) 与底层定义
定义 AI 可以在物理世界中执行的原子能力。利用 Python 原生的类型提示（Type Hinting）和 `pydantic` 生成供 LLM 使用的 Schema。

```python
# tools/system_tools.py
import subprocess
from pydantic import BaseModel, Field

class RunCommandArgs(BaseModel):
    command: str = Field(description="需要在系统终端中执行的 bash/shell 命令")

def run_system_command(args: RunCommandArgs) -> str:
    """极其强大的本地沙盒：执行任何 shell 命令并返回结果"""
    try:
        result = subprocess.run(args.command, shell=True, capture_output=True, text=True, timeout=10)
        return result.stdout or result.stderr
    except subprocess.TimeoutExpired:
        return "命令执行超时！"
    except Exception as e:
        return f"执行出错: {str(e)}"

# 工具集注册表
AVAILABLE_TOOLS = {
    "run_system_command": run_system_command,
    # 可在此无限扩充：search_web, write_local_file 等...
}
```

### 第二阶段：接入模型大脑与 Function Calling 引擎
配置与大模型的通信基建，使大模型能在回答普通文本与请求调用工具之间自由切换。

```python
# core/llm_client.py
import openai
import json

client = openai.Client()

def ask_brain_with_tools(messages, tools_schema):
    """
    带有工具调用 (Function Calling) 能力的模型请求入口
    """
    response = client.chat.completions.create(
        model="gpt-4o-mini", # 或配置你的本地模型
        messages=messages,
        tools=tools_schema,  # 注入刚刚由 Pydantic 抽取的工具说明书
        tool_choice="auto"   # 让模型自行决定是否需要用工具
    )
    return response.choices[0].message
```

### 第三阶段：构建灵魂系统（Agent Loop + Memory）
将上述系统组装，使其可以通过循环处理复杂的推理链（如：执行工具 -> 发现错误 -> 再思考 -> 换用其他工具尝试）。

```python
# core/agent_loop.py
from core.llm_client import ask_brain_with_tools
from tools.system_tools import AVAILABLE_TOOLS
from schemas import TOOL_SCHEMAS # 预先生成的 JSON 格式工具说明书

class Memory:
    def __init__(self):
        self.messages = [
            {"role": "system", "content": "你是我的私人本地超级助理 Mini-OpenClaw。你有权使用工具操作我的电脑。不要说废话，直接干活。"}
        ]
        
    def add(self, role, content, tool_call_id=None):
        msg = {"role": role, "content": content}
        if tool_call_id:
            msg['tool_call_id'] = tool_call_id
        self.messages.append(msg)
        # TODO: 在此处加入滑动窗口或 JSONL 落地逻辑，防止 token 爆炸

def run_agent_loop(user_input: str, memory: Memory) -> str:
    memory.add("user", user_input)
    
    while True: # 关键循环
        # 1. 大脑思考下一步
        ai_message = ask_brain_with_tools(memory.messages, TOOL_SCHEMAS)
        
        # 2. 如果大脑不需要工具，直接回复了文本对话，则循环结束
        if not ai_message.tool_calls:
            memory.add("assistant", ai_message.content)
            return ai_message.content
        
        # 3. 大脑请求使用工具，进入执行分支
        memory.messages.append(ai_message) # 记录大脑的“工具调用意向”
        
        for tool_call in ai_message.tool_calls:
            func_name = tool_call.function.name
            func_args = json.loads(tool_call.function.arguments)
            
            print(f"🔧 [Agent执行系统]: 正在调用工具 {func_name}，参数: {func_args}")
            
            # 4. 找到真工具并执行物理层动作
            tool_func = AVAILABLE_TOOLS.get(func_name)
            result = tool_func(**func_args) if tool_func else "Tool not found"
            
            # 5. 把工具执行的结果“递给”大模型，开始进入下一轮循环 (再思考)
            memory.add("tool", str(result), tool_call_id=tool_call.id)
```

### 第四阶段：入口网关与主动心跳 (Gateway & Heartbeat)
彻底让 Agent 摆脱打字框限制，成为一个真正的守护进程。

```python
# gateway/main.py
import time
import threading
from core.agent_loop import run_agent_loop, Memory

global_memory = Memory()

def heartbeat_runner():
    """定时唤醒线程：每 60 秒叫醒 AI 并注入一条隐形后台信息"""
    while True:
        time.sleep(60)
        print("💓 [Heartbeat]: 触发主动视察...")
        # 模拟后台事件：可以去读取系统的未读邮件、天气预警等
        invisible_context = "[系统心跳传入]：此时是晚上 8:00。请检查用户之前有没有交代晚上执行的排队任务？如果需要，请此时向用户播报，否则忽略。"
        
        # 注意：不要把心跳提示一直存在 memory 里塞爆上下文，它应该是临时丢进去立刻拿出来的。
        response = run_agent_loop(invisible_context, global_memory)
        if response and response.strip() and "忽略" not in response:
            print(f"🤖 [主动发起聊天]: {response}")

def chat_listener():
    """CLI/微信 前台收发室"""
    while True:
        user_input = input("\n[您] (输入 /exit 退出): ")
        if user_input == "/exit":
            break
        print("🤖 [Mini-OpenClaw 思考中...]")
        reply = run_agent_loop(user_input, global_memory)
        print(f"\n[AI]: {reply}")

if __name__ == "__main__":
    print("🚀 正在启动 Mini-OpenClaw 本地引擎...")
    
    # 启动心跳引擎
    heartbeat_thread = threading.Thread(target=heartbeat_runner, daemon=True)
    heartbeat_thread.start()
    
    # 启动命令行监听
    chat_listener()
```

## 4. 后续演进点 (Next Steps)
1. **持久化与滑动压缩 (Compaction)**：在 `Memory` 模块达到一定 token 后，调用大模型对前面的文本进行 summary。
2. **多端渠道适配 (Channel Bridge)**：把 `chat_listener` 的 CLI 终端换成 Telegram Bot 或 WeChat Hook 钩子。
3. **沙盒隔离 (Sandbox Security)**：把 `system_tools` 的执行环境用 `docker run` 限制起来，防止大模型抽风 rm -rf 删根目录。
4. **多模型灾备 (Model Fallback)**：当 OpenAI 连接超时时，能够无缝切回本地的 Ollama 模型接管运转。
