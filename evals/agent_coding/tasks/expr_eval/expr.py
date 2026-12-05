class EvalError(Exception):
    def __init__(self, message, position):
        super().__init__(message)
        self.position = position


def evaluate(text, variables=None):
    raise NotImplementedError
