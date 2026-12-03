# Short README demo (< 30 s). Regenerate: `make demo` (needs vhs, ttyd, ffmpeg).
Output ../assets/demo.gif
Set Shell bash
Set FontSize 18
Set Width 1200
Set Height 640
Set Padding 24
Set Theme { "name": "Ink", "black": "#0a0a0a", "red": "#bdbdbd", "green": "#f5f5f5", "yellow": "#e0e0e0", "blue": "#bdbdbd", "magenta": "#d6d6d6", "cyan": "#e0e0e0", "white": "#f5f5f5", "brightBlack": "#9a9a9a", "brightRed": "#d6d6d6", "brightGreen": "#ffffff", "brightYellow": "#eeeeee", "brightBlue": "#d6d6d6", "brightMagenta": "#e0e0e0", "brightCyan": "#eeeeee", "brightWhite": "#ffffff", "background": "#0a0a0a", "foreground": "#f5f5f5", "selection": "#2e2e2e", "cursor": "#f5f5f5" }
Set TypingSpeed 35ms

Hide
Type "source ../.venv/bin/activate && cd .. && export PS1='$ ' LLM_DECIDE_FAKE_SCRIPT=demo/fake-script.json && clear"
Enter
Show

Type `llm-decide ask "Stopped working after three days." --yes-no "Is this review positive?"`
Sleep 300ms
Enter
Sleep 2.5s

Type `llm-decide ask "Arrived two weeks late." --one-of "Main topic?" --options quality,price,delivery --no-logprobs --seed 1`
Sleep 300ms
Enter
Sleep 3s
Screenshot ../assets/demo.png

Type "llm-decide calibrate fixtures/calibration.jsonl --set questions/reviews.toml"
Sleep 300ms
Enter
Sleep 4s
