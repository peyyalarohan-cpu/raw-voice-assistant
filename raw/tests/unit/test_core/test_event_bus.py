"""
Unit tests — EventBus (backfilling a pre-existing coverage gap discovered
while building the Agentic Core, which depends on this bus for
EXECUTION_*/APPROVAL_NEEDED events).
"""
from __future__ import annotations

from raw.core.lifecycle.event_bus import Event, EventBus, EventType


class TestPublishAndDispatch:
    async def test_subscribed_handler_receives_published_event(self):
        bus = EventBus()
        received = []

        async def handler(event):
            received.append(event)

        bus.subscribe(EventType.EXECUTION_STARTED, handler)
        await bus.start()
        await bus.publish(Event(type=EventType.EXECUTION_STARTED, payload={"x": 1}))
        await bus.stop()

        assert len(received) == 1
        assert received[0].payload == {"x": 1}

    async def test_multiple_handlers_for_same_event_all_fire(self):
        bus = EventBus()
        calls = []

        async def handler_a(event):
            calls.append("a")

        async def handler_b(event):
            calls.append("b")

        bus.subscribe(EventType.ERROR, handler_a)
        bus.subscribe(EventType.ERROR, handler_b)
        await bus.start()
        await bus.publish(Event(type=EventType.ERROR))
        await bus.stop()

        assert sorted(calls) == ["a", "b"]

    async def test_unsubscribe_stops_future_delivery(self):
        bus = EventBus()
        received = []

        async def handler(event):
            received.append(event)

        bus.subscribe(EventType.ERROR, handler)
        bus.unsubscribe(EventType.ERROR, handler)
        await bus.start()
        await bus.publish(Event(type=EventType.ERROR))
        await bus.stop()

        assert received == []

    async def test_event_with_no_subscribers_does_not_error(self):
        bus = EventBus()
        await bus.start()
        await bus.publish(Event(type=EventType.WAKE_WORD_DETECTED))
        await bus.stop()  # must not raise / hang

    async def test_handler_exception_does_not_stop_other_handlers(self):
        bus = EventBus()
        calls = []

        async def bad_handler(event):
            raise RuntimeError("boom")

        async def good_handler(event):
            calls.append("good")

        bus.subscribe(EventType.ERROR, bad_handler)
        bus.subscribe(EventType.ERROR, good_handler)
        await bus.start()
        await bus.publish(Event(type=EventType.ERROR))
        await bus.stop()

        assert calls == ["good"]


class TestPublishNowait:
    async def test_delivers_when_queue_has_room(self):
        bus = EventBus()
        received = []

        async def handler(event):
            received.append(event)

        bus.subscribe(EventType.ERROR, handler)
        await bus.start()
        await bus.publish_nowait(Event(type=EventType.ERROR))
        await bus.stop()

        assert len(received) == 1

    async def test_drops_silently_when_queue_full(self):
        # No consumer running (bus.start() not called) — the queue fills up
        # and a further publish_nowait must not raise.
        bus = EventBus(queue_size=1)
        await bus.publish_nowait(Event(type=EventType.ERROR))
        await bus.publish_nowait(Event(type=EventType.ERROR))  # must not raise


class TestStopDrainsQueue:
    """Regression: discovered while building the Agentic Core's event
    publishing — stop() must not silently drop events that were already
    queued before it was called, even if the dispatch loop task hasn't had a
    chance to run even once yet (a real, 100%-reproducible race: start()
    schedules the loop via create_task but doesn't run it immediately, so if
    stop() flips _running to False before the loop's first iteration, the
    loop's `while self._running` check fails before it ever calls queue.get(),
    stranding every already-queued event)."""

    async def test_events_published_immediately_before_stop_are_still_delivered(self):
        bus = EventBus()
        received = []

        async def handler(event):
            received.append(event.type)

        bus.subscribe(EventType.EXECUTION_STARTED, handler)
        bus.subscribe(EventType.EXECUTION_PROGRESS, handler)
        bus.subscribe(EventType.EXECUTION_COMPLETE, handler)

        await bus.start()
        await bus.publish(Event(type=EventType.EXECUTION_STARTED))
        await bus.publish(Event(type=EventType.EXECUTION_PROGRESS))
        await bus.publish(Event(type=EventType.EXECUTION_COMPLETE))
        await bus.stop()

        assert received == [
            EventType.EXECUTION_STARTED,
            EventType.EXECUTION_PROGRESS,
            EventType.EXECUTION_COMPLETE,
        ]

    async def test_repeated_start_publish_stop_cycles_never_drop_events(self):
        # Run several times — the original bug was deterministic (100% of the
        # time), but assert across a handful of iterations for confidence.
        for _ in range(10):
            received = await self._one_start_publish_stop_cycle()
            assert received == [EventType.EXECUTION_STARTED]

    @staticmethod
    async def _one_start_publish_stop_cycle() -> list[EventType]:
        bus = EventBus()
        received: list[EventType] = []

        async def handler(event):
            received.append(event.type)

        bus.subscribe(EventType.EXECUTION_STARTED, handler)
        await bus.start()
        await bus.publish(Event(type=EventType.EXECUTION_STARTED))
        await bus.stop()
        return received
