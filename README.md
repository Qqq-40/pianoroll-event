# Pianoroll-event

Pianoroll-event converts binary piano rolls into token sequences and back.
Each measure spans 88 pitches and 16 time steps. A single 8-bit token captures
the note activity of two adjacent pitches over four consecutive time steps.
This yields 176 tokens per measure, arranged in four groups of 44.
