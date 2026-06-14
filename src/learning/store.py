"""In-memory learning event store for V1→V2 reasoning improvement."""

from __future__ import annotations

from src.models import LearningEvent


class LearningStore:
    """Simple in-memory store for learning events keyed by question ID.

    Attributes:
        _events: Mapping from question_id to list of LearningEvent objects.
    """

    def __init__(self) -> None:
        self._events: dict[str, list[LearningEvent]] = {}

    def add_event(self, event: LearningEvent) -> None:
        """Store a learning event under its question_id.

        Args:
            event: The LearningEvent to store.
        """
        if event.question_id not in self._events:
            self._events[event.question_id] = []
        self._events[event.question_id].append(event)

    def get_events_for_question(self, question_id: str) -> list[LearningEvent]:
        """Retrieve all learning events for a specific question.

        Args:
            question_id: The question identifier to look up.

        Returns:
            List of LearningEvent objects for that question, or empty list.
        """
        return list(self._events.get(question_id, []))

    def get_all_learnings(self) -> dict[str, list[LearningEvent]]:
        """Return a shallow copy of all stored learning events.

        Returns:
            Dictionary mapping question_id to list of LearningEvent objects.
        """
        return {qid: list(events) for qid, events in self._events.items()}
