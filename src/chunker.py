from typing import List, Dict, Any


def chunk_documents(
    documents: List[Dict[str, Any]],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> List[Dict[str, Any]]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks = []
    chunk_id = 0

    for doc in documents:
        text = doc["text"]
        filename = doc["filename"]
        page_number = doc["page_number"]
        n = len(text)

        # Slide a window over the text, snapping boundaries to whitespace so we
        # never split a word in half.
        start = 0
        chunk_index = 0

        while start < n:
            end = min(start + chunk_size, n)

            # Pull `end` back to the last whitespace inside the window so the
            # chunk ends on a word boundary (unless there is no space at all).
            if end < n:
                space = text.rfind(" ", start, end)
                if space > start:
                    end = space

            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "filename": filename,
                        "page_number": page_number,
                        "chunk_index": chunk_index,
                        "text": chunk_text,
                        "char_start": start,
                        "char_end": end,
                    }
                )
                chunk_id += 1
                chunk_index += 1

            if end >= n:
                break

            # Move window forward, keeping `chunk_overlap` chars of context and
            # snapping the new start forward to the next word boundary.
            next_start = end - chunk_overlap
            if next_start <= start:
                next_start = start + 1  # guarantee forward progress
            space = text.find(" ", next_start, end)
            if space != -1:
                next_start = space + 1
            start = next_start

    print(
        f"Generated {len(chunks)} chunk(s) from {len(documents)} page(s) "
        f"[size={chunk_size}, overlap={chunk_overlap}]"
    )
    return chunks
