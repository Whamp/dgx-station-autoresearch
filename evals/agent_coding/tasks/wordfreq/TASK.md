# Word frequency CLI

Write `wordfreq.py`, a command-line tool:

    python3 wordfreq.py [--top N] [--min-length L] [--ignore-case] FILE [FILE ...]

- A word is a match of the regex `[A-Za-z0-9']+` with leading and trailing apostrophes removed. Ignore a match that is empty after removing them.
- Count words across all files. `-` as a file name means standard input.
- `--min-length L` (default 1): ignore words shorter than `L` characters.
- `--ignore-case`: count case-insensitively and print words in lower case.
- `--top N` (default 10): print at most `N` lines. `--top 0` prints all words.
- Print one line per word: `<count>\t<word>`. Sort by count, highest first, then by word in ascending code-point order.
- If any file cannot be read, print `error: cannot read <name>` to stderr, print nothing to stdout, and exit with status 2.
- Use only the Python standard library.
