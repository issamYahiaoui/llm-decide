# Walkthrough video (1 to 3 minutes) with on-screen captions.
# Regenerate: `make demo` (needs vhs, ttyd, ffmpeg).
Output ../docs/walkthrough.mp4
Set Shell bash
Set FontSize 20
Set Width 1280
Set Height 720
Set Padding 28
Set Theme { "name": "Ink", "black": "#0a0a0a", "red": "#bdbdbd", "green": "#f5f5f5", "yellow": "#e0e0e0", "blue": "#bdbdbd", "magenta": "#d6d6d6", "cyan": "#e0e0e0", "white": "#f5f5f5", "brightBlack": "#9a9a9a", "brightRed": "#d6d6d6", "brightGreen": "#ffffff", "brightYellow": "#eeeeee", "brightBlue": "#d6d6d6", "brightMagenta": "#e0e0e0", "brightCyan": "#eeeeee", "brightWhite": "#ffffff", "background": "#0a0a0a", "foreground": "#f5f5f5", "selection": "#2e2e2e", "cursor": "#f5f5f5" }
Set TypingSpeed 22ms

Hide
Type `source ../.venv/bin/activate && cd .. && export PS1='$ ' LLM_DECIDE_FAKE_SCRIPT=demo/fake-script.json && say() { printf '\n\033[1;35m# %s\033[0m\n\n' "$*"; } && clear`
Enter
Show

Type "say 'Verdict: ask a model a typed question, get a probability per answer.'"
Enter
Sleep 4s
Type "say '1. A yes/no question. One request, max 1 token, top-20 log-probabilities.'"
Enter
Sleep 3s
Type `llm-decide ask "Sturdy, quiet, and easy to clean." --yes-no "Is this review positive?"`
Enter
Sleep 7s
Type "clear"
Enter

Type "say '2. One of N options. Keys are letters, so each answer is a single token.'"
Enter
Sleep 3s
Type `llm-decide ask "Support never answered my emails." --one-of "Main topic?" --options quality,price,delivery,"customer service"`
Enter
Sleep 8s
Type "clear"
Enter

Type "say '3. No log-probabilities? It samples 20 times and reports 95% Wilson intervals.'"
Enter
Sleep 3s
Type `llm-decide ask "Lasted a year, then the hinge broke; support replaced it in a week." --scale "How useful is this review?" --no-logprobs --seed 7`
Enter
Sleep 10s
Type "clear"
Enter

Type "say '4. Questions live in versioned sets. The lock file pins each version to a hash.'"
Enter
Sleep 3s
Type "cat questions/reviews.toml | head -12"
Enter
Sleep 7s
Type "llm-decide lock --check questions/*.toml"
Enter
Sleep 5s
Type "say 'Edit a question without bumping the version and the lock refuses it:'"
Enter
Sleep 3s
Type "sed 's/overall positive/positive/' questions/reviews.toml > /tmp/edited.toml && llm-decide lock --check /tmp/edited.toml"
Enter
Sleep 7s
Type "clear"
Enter

Type "say '5. Failures never raise. A timeout comes back as a typed result.'"
Enter
Sleep 3s
Type `python -c "import asyncio; from llm_decide import *; d = Decider(FakeProvider(delay_s=1), 'm', DecideOptions(timeout_s=0.1)); print(asyncio.run(d.decide(YesNo(id='q', text='?'), 'x')).model_dump_json(indent=1))"`
Enter
Sleep 9s
Type "clear"
Enter

Type "say '6. Calibration: does a stated 80% come true 80% of the time?'"
Enter
Sleep 3s
Type "llm-decide calibrate fixtures/calibration.jsonl --set questions/reviews.toml --out build/calibration.html"
Enter
Sleep 10s
Type "say 'The same run as a self-contained HTML reliability report, built in CI.'"
Enter
Sleep 4s
Type "clear"
Enter

Type "say '7. As a judge for agent trajectories (contract C1), with a pass threshold.'"
Enter
Sleep 3s
Type `python -c "from llm_decide import *; from llm_decide.adapters.files import load_question_set as L, load_script as S; import json; j = TrajectoryJudge(Decider(FakeProvider(S('demo/fake-script.json')), 'm'), L('questions/trajectory.toml'), 'task_completed', 0.7); v = j.judge_sync(json.load(open('fixtures/trajectory.json'))); print('passed:', v.passed, '|', v.explain())"`
Enter
Sleep 9s
Type "say 'Point it at any OpenAI-compatible endpoint: LLM_DECIDE_PROVIDER=openai.'"
Enter
Sleep 6s
