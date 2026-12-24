"""Role + property filtering. Applied INSIDE the vector search, before any text reaches the LLM."""

ROLE_LEVELS = {"guest": ["guest"], "employee": ["guest", "employee"]}


def build_filter(role, hotel_id):
    levels = ROLE_LEVELS.get(role, ["guest"])  # unknown role -> least privilege
    return {"$and": [
        {"access_level": {"$in": levels}},
        {"hotel_id": {"$in": [hotel_id, "all"]}},  # 'all' = shared docs like employee SOP
    ]}


def is_allowed(meta, role, hotel_id):
    """Second safety check after retrieval (defence in depth)."""
    return (meta.get("access_level") in ROLE_LEVELS.get(role, ["guest"])
            and meta.get("hotel_id") in (hotel_id, "all"))
