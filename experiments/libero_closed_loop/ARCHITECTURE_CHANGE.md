2026-10-20 用户明确要求只替换运动生成器，动力学和关节控制完整复用 LIBERO。

已恢复 preset_runtime.py 原文件。此前 results/nominal40、tolerance5_four 及其他未标 native 的结果来自已撤回的共享物理后端扩展，不作为正式迁移结果。数据保留供追溯。后续 native_* 结果通过原生 env.step 执行，无额外速度前馈、插值或手工物理步进。
