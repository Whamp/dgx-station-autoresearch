# Fix the CSV parser

`csvparse.parse(text)` returns a list of records, each a list of string fields. The current implementation has bugs. Fix it so it follows these rules:

- Fields are separated by `,`. Records end with `\n` or `\r\n`.
- A field may be quoted with `"`. A quoted field may contain commas, `\n`, `\r\n`, and doubled quotes `""`, which stand for one `"`. The surrounding quotes are not part of the value.
- A single trailing line ending at the end of the text does not create an extra record. `parse("")` returns `[]`.
- An empty line in the middle of the text is a record with one empty field: `[""]`.
- A trailing comma means a final empty field: `"a,"` is `[["a", ""]]`.
- An unterminated quoted field raises `ValueError`.
- Do not use the `csv` module.
