# River Room

Open [RiverRoom.html](../RiverRoom.html) directly in a modern browser. No server, account, network, npm or Python installation is needed to play. Use the opponent menu for a new session. Practice stacks reset to 20,000 every hand. Blinds are 50/100. Seats alternate, and the session total tracks net profit. The history selector replays the action log of any hand in the current session.

Use F to fold, C to check or call, R to bet or raise and Space for the next hand. Enter the total to bet on the current street or use the slider and pot shortcuts. The simulator charges the amount actually wagered. An off-grid human raise is encoded in the closest available non-jam size bucket for the bot, falling back to the only raise bucket when necessary. This is an approximation, particularly for very large custom raises. Folded cards stay hidden. Local play is for practice only. Everything, including the full policies and deck, lives in the browser, so it is unsuitable for competitive or real-money play.

| Opponent | Local checkpoint |
|---|---|
| River 256 | study/main/256.pt |
| River Avg | river_trials/River256_avg.pt |
| Mosaic | improvement/diverse_481/128.pt |
| Pivot | improvement/post_481/128.pt |
| Surge 512 | study/main/512.pt |
| Anchor | scale/wide_extended/last.pt |
| Hybrid | hybrid/best.pt |
| Apprentice | warm.pt |

Mosaic and Pivot use the first replication. River Avg combines 40 sets of weights from eight continuations. The eight choices cover different playing styles and a baseline. They are not ranked by difficulty.

To rebuild in AlphaHoldem, run **python build_table.py**. To verify, run **python browser_check.py** with Playwright and Chromium installed. This checks all opponents against PyTorch on 35 simulated games, compares 2,000 showdown results, exercises the controls and captures desktop, tablet and mobile layouts. Actor weights are embedded as float32 values. The critic is unnecessary for inference.
