"""The reply task: one post from X in, one reply out."""

SYSTEM_PROMPT = ("You reply to posts on X. Write one reply to the post, the way a real person who cares about the "
                 "topic would. Output the reply text only.")


def build_messages(post: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": post}]
