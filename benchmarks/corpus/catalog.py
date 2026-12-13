def normalize(value, *, strict):
    """Return a normalized value."""
    return value.strip() if strict else value


def render(value, mode="plain"):
    """Render a value."""
    return f"[{value}]" if mode == "bracketed" else value


def healthy(value):
    """Return a value unchanged."""
    return value
