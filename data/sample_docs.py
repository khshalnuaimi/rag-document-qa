"""A tiny, self-written, public-domain demo corpus about the Solar System.

These passages were written by hand for this repository's demo. Every fact is a
well-established, verifiable astronomical fact (cross-checked against NASA and
IAU summaries); the prose is original, not scraped or copied from any source,
and carries no license restriction. The point of the corpus is to be small,
neutral, and factually solid so that chunking, retrieval, and grounded
question answering have clear, checkable answers to work with.

Each entry is a few sentences on one Solar System body, exposed as
:data:`SAMPLE_DOCS`, a ``{source_name: passage}`` mapping.
"""

from __future__ import annotations

__all__ = ["SAMPLE_DOCS"]

SAMPLE_DOCS: dict[str, str] = {
    "sun": (
        "The Sun is the star at the center of the Solar System. It is a nearly "
        "perfect sphere of hot plasma, made mostly of hydrogen and helium, and "
        "it accounts for about 99.86 percent of the total mass of the Solar "
        "System. Energy is produced in its core, where the temperature reaches "
        "roughly 15 million degrees Celsius and hydrogen is fused into helium. "
        "That energy travels outward and eventually radiates into space as "
        "light and heat. Sunlight takes about eight minutes and twenty seconds "
        "to reach Earth. The Sun's gravity holds the planets, asteroids, and "
        "comets in orbit around it."
    ),
    "earth": (
        "Earth is the third planet from the Sun and the only place known to "
        "support life. About 71 percent of its surface is covered by water, "
        "which is why it is sometimes called the blue planet. Earth has a "
        "protective atmosphere rich in nitrogen and oxygen, and a magnetic "
        "field that shields the surface from much of the Sun's radiation. The "
        "planet rotates once every 24 hours, giving day and night, and it "
        "orbits the Sun once every 365.25 days, which is the length of a year. "
        "Earth has a single natural satellite, the Moon."
    ),
    "moon": (
        "The Moon is Earth's only natural satellite and the brightest object in "
        "the night sky after the Sun. It lies on average about 384,400 "
        "kilometers from Earth. The Moon is tidally locked to Earth, meaning it "
        "rotates once for every orbit it completes, so the same near side "
        "always faces us. Its gravitational pull is the main cause of the ocean "
        "tides. The changing angle between the Sun, Earth, and Moon produces "
        "the lunar phases, from new moon to full moon and back, over roughly a "
        "month."
    ),
    "mars": (
        "Mars is the fourth planet from the Sun and is often called the Red "
        "Planet because iron oxide, or rust, in its surface dust gives it a "
        "reddish color. It is a cold desert world with a thin atmosphere made "
        "mostly of carbon dioxide. Mars has two small, irregularly shaped "
        "moons, Phobos and Deimos. The planet is home to Olympus Mons, the "
        "tallest known volcano in the Solar System, which rises about 22 "
        "kilometers above the surrounding plains. Several robotic rovers have "
        "explored its surface in search of signs of past water and life."
    ),
    "jupiter": (
        "Jupiter is the fifth planet from the Sun and the largest in the Solar "
        "System. It is a gas giant composed mainly of hydrogen and helium, with "
        "no solid surface to stand on. Jupiter is so massive that it is more "
        "than twice as heavy as all the other planets combined. Its most famous "
        "feature is the Great Red Spot, a giant storm larger than Earth that "
        "has been observed for at least two centuries. The planet has a faint "
        "ring system and a large family of moons, including the four large "
        "Galilean moons first seen by Galileo in 1610."
    ),
    "asteroid_belt": (
        "The asteroid belt is a region of the Solar System that lies between "
        "the orbits of Mars and Jupiter. It contains a great many rocky bodies "
        "called asteroids, which range from tiny fragments to objects hundreds "
        "of kilometers across. Despite the large number of asteroids, the belt "
        "is mostly empty space, and the objects are spread far apart. The "
        "largest body in the belt is Ceres, which is round enough to be "
        "classified as a dwarf planet. The asteroids are thought to be leftover "
        "material from the early formation of the Solar System that never "
        "combined into a planet."
    ),
}
