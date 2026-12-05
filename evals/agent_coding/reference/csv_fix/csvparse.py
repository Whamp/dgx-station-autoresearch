def parse(text):
    rows, row, field = [], [], []
    i, n = 0, len(text)
    in_q = False
    started = False
    while i < n:
        ch = text[i]
        if in_q:
            if ch == '"':
                if i + 1 < n and text[i + 1] == '"':
                    field.append('"'); i += 2; continue
                in_q = False; i += 1; continue
            field.append(ch); i += 1; continue
        if ch == '"':
            in_q = True; started = True; i += 1; continue
        if ch == ',':
            row.append(''.join(field)); field = []; started = True; i += 1; continue
        if ch == '\n' or (ch == '\r' and i + 1 < n and text[i + 1] == '\n'):
            row.append(''.join(field)); rows.append(row); row, field = [], []; started = False
            i += 2 if ch == '\r' else 1; continue
        field.append(ch); started = True; i += 1
    if in_q:
        raise ValueError("unterminated quote")
    if started or field or row:
        row.append(''.join(field)); rows.append(row)
    return rows
