"""Structured disaster-audio text prompts and category mappings for SonicLens.

The descriptions in this module are sourced from Phase 1 research
(``docs/phase_1/initial_disaster_audio_descriptions.md``) and aligned with the
six candidate disaster categories used in the FSD50K pilot manifest:
- Human Distress
- Emergency Signals
- Explosions and Impacts
- Water-related Events
- Weather Events
- Rescue and Machinery

Plus optional competing non-disaster ambient descriptions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

DISASTER_CATEGORIES: tuple[str, ...] = (
    "Human Distress",
    "Emergency Signals",
    "Explosions and Impacts",
    "Water-related Events",
    "Weather Events",
    "Rescue and Machinery",
)

NON_DISASTER_CATEGORY: str = "Non-Disaster Ambient"

DISASTER_PROMPTS: dict[str, list[str]] = {
    "Human Distress": [
        "A person shouting loudly for help",
        "People screaming in panic during an emergency",
        "A human voice calling out for rescue",
        "Crying and distressed shouting in the background",
    ],
    "Emergency Signals": [
        "An emergency vehicle siren wailing",
        "An ambulance or fire truck siren approaching",
        "A loud civil defense warning siren",
        "A piercing emergency alarm ringing continuously",
    ],
    "Explosions and Impacts": [
        "A loud explosion followed by debris",
        "A sudden blast and booming shockwave",
        "A distant muffled explosion",
        "A building collapsing with heavy crashing sounds",
        "Concrete and rubble crashing down",
        "Heavy debris falling and shattering",
        "Wood and metal structures cracking and collapsing",
    ],
    "Water-related Events": [
        "Fast rushing floodwater flowing violently",
        "Heavy surging water crashing against obstacles",
        "Torrential rain and rushing water",
        "Deep turbulent water flowing rapidly",
    ],
    "Weather Events": [
        "Rocks and soil sliding down a hillside",
        "Strong howling wind during a severe storm",
        "Loud thunderclaps and heavy storm rain",
    ],
    "Rescue and Machinery": [
        "Heavy rescue machinery and drilling equipment operating",
        "A chainsaw or concrete saw cutting through debris",
        "A helicopter hovering overhead during a rescue",
        "Two-way radio chatter and static from rescue teams",
    ],
}

NON_DISASTER_PROMPTS: dict[str, list[str]] = {
    NON_DISASTER_CATEGORY: [
        "Ordinary construction machinery and hammering at a work site",
        "Regular urban road traffic and vehicle engines passing",
        "Heavy rain falling steadily without rushing floodwater",
        "Quiet ambient wind or low background noise",
    ],
}


@dataclass(frozen=True)
class PromptEntry:
    """Single candidate text description associated with a SonicLens category."""

    category: str
    description: str
    is_disaster: bool = True


def get_category_prompts(include_non_disaster: bool = False) -> dict[str, list[str]]:
    """Return a copy of category-to-descriptions mappings."""
    prompts = {cat: list(descs) for cat, descs in DISASTER_PROMPTS.items()}
    if include_non_disaster:
        for cat, descs in NON_DISASTER_PROMPTS.items():
            prompts[cat] = list(descs)
    return prompts


def get_prompt_entries(
    include_non_disaster: bool = False,
    categories: Sequence[str] | None = None,
) -> list[PromptEntry]:
    """Return a flat list of :class:`PromptEntry` items.

    Args:
        include_non_disaster: Whether to include competing non-disaster prompts.
        categories: Optional subset of category names to include.

    Raises:
        ValueError: If any requested category is unknown or no prompts remain.
    """
    all_prompts = get_category_prompts(include_non_disaster=include_non_disaster)
    if categories is not None:
        unknown = [c for c in categories if c not in all_prompts]
        if unknown:
            raise ValueError(f"Unknown prompt categories: {unknown}")
        selected_categories = list(categories)
    else:
        selected_categories = list(all_prompts.keys())

    entries: list[PromptEntry] = []
    for category in selected_categories:
        is_disaster = category != NON_DISASTER_CATEGORY
        for description in all_prompts[category]:
            entries.append(
                PromptEntry(
                    category=category,
                    description=description,
                    is_disaster=is_disaster,
                )
            )

    if not entries:
        raise ValueError("Prompt list cannot be empty.")
    return entries


def flatten_prompts(
    include_non_disaster: bool = False,
    categories: Sequence[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Return parallel lists of ``(descriptions, categories)``."""
    entries = get_prompt_entries(
        include_non_disaster=include_non_disaster,
        categories=categories,
    )
    return [e.description for e in entries], [e.category for e in entries]
