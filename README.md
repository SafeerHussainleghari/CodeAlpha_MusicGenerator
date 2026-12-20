# AI music generator

CodeAlpha AI internship · Task 3 · Safeer Hussain

## Run locally

On Windows with Python 3.12 and the py launcher, double-click Start.bat. Alternatively open this folder in VS Code and run these PowerShell commands.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest
.\.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:8053/ while the terminal is running. Stop with Ctrl+C. The app runs locally for demonstration. If the port is busy, stop the earlier instance.

## Try it and understand the code

Press Play to hear the example. Try High variation and Generate. Compare that with New seed. Click Save MIDI and check the downloaded .mid file. Play uses a simple synthesized sound. MIDI stores note instructions, so the sound depends on the player.

music.py builds 48 original synthetic MIDI studies from 12 hand-written motifs at four scale offsets. It reads the files back as sequences of 32 note indices. The reader is designed for this corpus only. It does not import arbitrary songs.

Two recurrent layers with 32 hidden units each learn to predict the next pitch. Training uses backpropagation through time and Adam. The included model.npz is ready to use. Run python music.py to rebuild the corpus, train for 150 epochs and recreate sample.mid. training.txt records epoch and mean training cross-entropy. This measures fit on training data only. Small datasets can lead to repeated phrases.

The model samples each new pitch from a probability distribution. Higher temperature spreads probability across more notes. Tempo controls playback speed. Rhythm stays fixed at eighth notes and there is one voice. The app exports format 0 MIDI.

## Files

- app.py handles local HTTP requests.
- index.html contains the interface, styling and browser logic.
- test_app.py checks the main behavior.
- requirements.txt lists dependencies.
