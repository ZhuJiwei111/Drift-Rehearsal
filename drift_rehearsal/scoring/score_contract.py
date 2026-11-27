"""Integer scales for auxiliary Judge responses."""

def validate_scores(reply, **limits):
    """Reject incomplete, noninteger or out-of-range scores before aggregation."""
    if not isinstance(reply, dict):
        raise ValueError("Judge response must be an object")
    for field, maximum in limits.items():
        value = reply.get(field)
        if type(value) is not int or not 0 <= value <= maximum:
            raise ValueError(f"{field} must be an integer from 0 to {maximum}; got {value!r}")
    return reply
