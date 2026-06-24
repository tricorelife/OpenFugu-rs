# WeChat 07 Ultra DAG

Title text: Fugu-Ultra：Conductor 生成 DAG

Create a technical workflow diagram plus terminal snippet:

Terminal snippet:
[serve] engine: Fugu-Ultra
[serve] conductor: deepseek-chat@.../v1
问：算 12×8，再说结果是不是偶数
→ The result is 96, which is even.

Diagram: DeepSeek conductor creates a 3-step DAG:
1. 计算 12×8
2. 判断奇偶
3. 汇总回答

Use a clean DAG with arrows, node access visibility, and a worker pool below. The conductor should be visually separate from the worker pool.

