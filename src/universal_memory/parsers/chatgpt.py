from dataclasses import dataclass

@dataclass
class ParsedMessage:
    role: str
    text: str

@dataclass
class ParsedConversation:
    external_id: str
    title: str | None
    messages: list[ParsedMessage]

def parse_chatgpt_export(raw_data: list[dict]) -> list[ParsedConversation]:
    conversations: list[ParsedConversation] = []

    for conv in raw_data:
        external_id = conv.get("id")
        if not external_id:
            continue
        

        mapping = conv.get("mapping") or {}
        current_node = conv.get ("current_node")


        #Walk backwards from current_node to the root, then reverse
        nodes: list[dict] = []
        visited: set[str] = set()
        node_id = current_node

        while node_id and node_id not in visited:
            visited.add(node_id)
            node = mapping.get(node_id)
            if not node: 
                break
            nodes.append(node)
            node_id = node.get("parent")

        nodes.reverse()

        messages: list[ParsedMessage] = []
        for node in nodes:
            message = node.get("message")
            if not message:
                continue
            role = (message.get("author") or {}).get("role")
            if role not in ("user", "assistant"):
                continue
            
            parts = (message.get("content") or {}).get("parts") or []
            text_parts = [p for p in parts if isinstance(p, str)]
            text = "\n".join(text_parts).strip()

            if text:
                messages.append(ParsedMessage(role=role, text=text))

        if messages:
            conversations.append(
                ParsedConversation(
                    external_id=str(external_id),
                    title=conv.get("title"),
                    messages=messages,
                )
            )
    
    return conversations

