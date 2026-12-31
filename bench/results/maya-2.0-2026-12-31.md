# Maya 2.0.0 on Marvin (2026-12-31): far slower than 1.2.x here, not adopted

3090 + ZOTAC 5060 Ti, Nano loaded on the other two cards. Signed release bundle, cuda13 pack. Engine timed directly
(`maya-core --tokens`, 2,048-token prompt, 128 tokens written, 32K context):

| Model | Run | Read tok/s | Write tok/s |
|---|---|---|---|
| DeepSeek 1214 Maya-S | no drafts | 28.7 | 6.2 |
| DeepSeek 1214 Maya-S | DSpark | 28.5 | 6.1 |
| DeepSeek 1214 Maya-S | expert and TP switches forced | 31.4 | 8.3 |
| GLM-5.3-Flash Maya-L | defaults | 9.4 | 6.4 |

Through its server at 400K, with the config its own importer wrote: 6.3 tok/s. The engine log says tensor parallel is off
("heterogeneous": mixed cards). Not tried: all four cards, a source build.

DeepSeek pair on the old engine, same evening (bench/llm_bench.py, 3 runs each; llm-maya-pair-1.2.39 / 1.2.48 files):
1.2.39 essay 48.0-49.8, 30K read 1,445-1,486, after 44.2-46.0; 1.2.48 46.6-51.5 / 1,420-1,457 / 43.8-46.2 (level).

Still to do: GLM and maya-deepseek-max, 1.2.39 against 1.2.48, then the switch. Scripts and configs:
~/lab/maya-2.0-test; 1.2.48 is built in ~/lab/maya-1248. The live entries still run 1.2.39.
