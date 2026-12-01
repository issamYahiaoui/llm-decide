# Short README demo (< 30 s). Regenerate: `make demo` (needs vhs, ttyd, ffmpeg).
Output ../assets/demo.gif
Set Shell bash
Set FontSize 18
Set Width 1200
Set Height 640
Set Padding 24
Set Theme "GitHub Dark"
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
