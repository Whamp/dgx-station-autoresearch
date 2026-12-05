# Expression evaluator

Implement `evaluate(text, variables=None)` in `expr.py`. It returns the value of an arithmetic expression as an `int` or a `float`. `variables` maps names to numbers; do not modify it. Invalid input raises `EvalError` (already defined in `expr.py`), never any other exception type.

## Tokens

Spaces and tabs between tokens are ignored.

- **Number**: one or more digits `0-9`, optionally followed by `.` and one or more digits, as in `12` or `3.25`. A number with a `.` is a `float`; one without is an `int`. A `.` that is not between two digits is not part of any token, so `5.` and `.5` are errors.
- **Name**: a letter `A-Z`/`a-z` or `_`, then any number of letters, digits and `_`.
- **Symbols**: `+ - * / // % ** ( ) ,`. Read `**` and `//` as one token each.

Any other character is an error.

## Grammar

From lowest to highest precedence:

1. Binary `+` and `-`, left-associative.
2. Binary `*`, `/`, `//` and `%`, left-associative.
3. Unary `+` and `-` as prefixes, which can repeat (`--3` is `3`).
4. `**`, right-associative. It binds tighter than a unary operator on its left, so `-2 ** 2` is `-4`, and its right operand may itself start with unary operators, so `2 ** -1` is `0.5`.
5. A number, a name, a function call, or an expression in parentheses.

A function call is a name followed by `(`, zero or more comma-separated argument expressions and `)`. The functions are `abs` (exactly one argument), `min` and `max` (one or more arguments). Calling any other name, or calling with the wrong number of arguments, is an error. A name not followed by `(` is a variable and must be in `variables`.

## Values

The operators work as in Python for `int` and `float`: `/` always gives a `float`, `//` and `%` round toward negative infinity, and `int ** int` stays an `int` unless the exponent is negative. Division, `//` or `%` by zero, and `0 ** negative`, are errors.

## Error positions

`EvalError` has a `position` attribute: a 0-based index into `text`.

- For a character that is not part of any token, it is that character's index.
- For a token that is not allowed where it appears, it is the index of the token's first character.
- When the text ends too early (including empty text), it is `len(text)`.
- For an unknown variable, an unknown function or a wrong number of arguments, it is the index of the name.
- For division by zero and `0 ** negative`, it is the index of the operator.
