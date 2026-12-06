"""A seeded synthetic corpus with known answers and planted failures.

The product is invented: the Verdella V2, a dual-boiler home espresso machine, documented by
a manual, support articles and a FAQ, next to pages about its predecessor, the V1 (an
archived manual, forum threads and service notes). Every number in the docs is drawn from
random.Random(seed), so the same seed writes the same bytes on any machine.

Three failure patterns are planted, each in questions that no lexical config can answer:

- vocabulary: the question shares no term with the document that answers it ("How hard do
  I push down on the grounds?" against a page that says "about 15 kg of force").
- split: the answer is a four-sentence procedure that straddles a paragraph break, longer
  than a sentence window, and placed so a fixed-size chunk boundary cuts it too. The
  generator checks every demo chunker and shifts the procedure until none can hold it.
- distractor: the V2 page answers in plain words while three V1 pages repeat the
  question's exact terms, so they fill the top k.

Everything else is answerable by at least one config. `PLANTED` lists the planted question
ids for the default seed; the test suite checks the report finds exactly these, grouped by
exactly these causes.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from .chunking import ChunkerSpec, ranges
from .corpus import InputError
from .text import contains_span, terms

SEED = 7

DEMO_CHUNKERS = (
    ChunkerSpec("fixed", size=80, overlap=20),
    ChunkerSpec("paragraph", max_words=160),
    ChunkerSpec("sentence", window=3, stride=2),
)

DEMO_TOML = """\
# rag-eval config for the synthetic Verdella V2 docs. Every
# key is optional; README.md lists the defaults.

[eval]
k = [1, 3, 5, 10]
primary_k = 5
rank_by = "answered"
bootstrap = 1000
seed = 7
vocab_overlap_max = 0.34

[[chunker]]
kind = "fixed"
size = 80
overlap = 20

[[chunker]]
kind = "paragraph"
max_words = 160

[[chunker]]
kind = "sentence"
window = 3
stride = 2

[[retriever]]
kind = "bm25"
k1 = 1.2
b = 0.75

[[retriever]]
kind = "tfidf"

[[retriever]]
kind = "hybrid"
of = ["bm25", "tfidf"]
rrf_k = 60
"""

# value pools for the {placeholders} in facts; one draw per fact
VALUES: dict[str, list[str]] = {
    "litres": ["40", "50", "60", "80"],
    "temp": ["91", "92", "93", "94"],
    "temp2": ["124", "126", "128", "130"],
    "sec": ["6", "8", "10", "12"],
    "grams": ["17", "18", "19", "20"],
    "yield": ["36", "38", "40", "42"],
    "ml": ["120", "150", "180", "200"],
    "months": ["6", "9", "12"],
    "weeks": ["2", "3", "4"],
    "mins": ["15", "20", "30", "45"],
    "kg": ["12", "15", "18"],
    "bar": ["1.2", "1.4", "1.5", "1.6"],
    "pbar": ["8", "9", "10"],
    "dial": ["4", "5", "6", "7"],
    "code": ["21", "24", "31", "37"],
    "days": ["14", "30", "45"],
    "years": ["2", "3"],
    "watts": ["1450", "1600", "1800"],
    "litre": ["2.0", "2.2", "2.5"],
    "weight": ["11", "12", "14"],
    "jug": ["350", "450", "600"],
    "cups": ["30", "40", "60"],
    "hard": ["3", "4", "5"],
    "deg": ["40", "45", "50"],
    "tray": ["600", "750", "900"],
}


@dataclass(frozen=True)
class Fact:
    heading: str
    sentence: str
    question: str | None = None
    answer: str | None = None
    span_only: bool = False


@dataclass(frozen=True)
class DocSpec:
    slug: str
    title: str
    intro: str
    facts: tuple[Fact, ...]


def F(heading: str, sentence: str, question: str | None = None, answer: str | None = None,
      span_only: bool = False) -> Fact:
    return Fact(heading, sentence, question, answer, span_only)


DOCS: tuple[DocSpec, ...] = (
    # ---------------------------------------------------------------- manual
    DocSpec("manual/unboxing", "Unboxing and parts",
            "This page lists what ships with the Verdella V2 and what to keep.", (
        F("In the box", "The box holds the machine, a single basket, a double basket, a blind "
          "basket, a steel tamper and a {jug} ml milk jug.",
          "What size is the milk jug included in the box?", "a {jug} ml milk jug"),
        F("Packaging", "Keep the foam inserts, because shipping the V2 for a warranty repair "
          "without them voids transport cover.",
          "Why should I keep the foam inserts from the packaging?",
          "shipping the V2 for a warranty repair without them voids transport cover"),
        F("Packaging", "Peel the blue protective film from the side panels before the first "
          "heat-up, or it bakes on."),
    )),
    DocSpec("manual/first-setup", "First setup",
            "Follow these steps once, before the first shot.", (
        F("Placement", "Leave {deg} mm of clearance above the V2 so the top vents can breathe.",
          "How much clearance does the V2 need above it?", "{deg} mm of clearance"),
        F("Tap water", "During first setup, set the level to {hard} on the menu if your tap "
          "water reads hard.", None, None),
        F("Language", "The display language and units are chosen on the welcome screen and "
          "can be changed later under Settings, then Region.",
          "Where do I change the display language later?", "under Settings, then Region"),
    )),
    DocSpec("manual/water-tank", "Water tank",
            "The removable reservoir sits behind the drip guard.", (
        F("Capacity", "The reservoir holds {litre} litres."),
        F("Refilling", "Lift the reservoir straight up; tilting it spills the residue in the "
          "intake valve.",
          "How should the reservoir be lifted out for refilling?",
          "Lift the reservoir straight up"),
        F("Refilling", "A float switch stops the pump when the reservoir drops below 300 ml, "
          "and the display shows a blue drop.",
          "What does the blue drop on the display mean?",
          "the reservoir drops below 300 ml"),
    )),
    DocSpec("manual/water-filter", "Water filter",
            "The V2 accepts the Verdella Rivelle filter cartridge.", (
        F("Changing the filter", "Replace the Rivelle cartridge every {months} months or "
          "after {litres} litres, whichever comes first.",
          "How often should the Rivelle cartridge be replaced?",
          "every {months} months or after {litres} litres"),
        F("Soaking", "Soak a new cartridge upright in cold water for five minutes until no "
          "bubbles rise.",
          "How long do I soak a new Rivelle cartridge?", "for five minutes until no bubbles"),
    )),
    DocSpec("manual/pulling-shots", "Pulling a shot",
            "A shot on the V2 is timed from the moment the pump starts.", (
        F("Recipe", "The starting recipe is {grams} g of coffee in and {yield} g of espresso "
          "out in 25 to 30 seconds.",
          "What is the starting recipe for a double espresso?",
          "{grams} g of coffee in and {yield} g of espresso out"),
        F("Reading the dial", "A full extraction shows about {pbar} on the dial."),
        F("Timing", "The shot timer on the display starts with the pump and freezes two "
          "seconds after it stops.",
          "When does the shot timer freeze?", "freezes two seconds after it stops"),
    )),
    DocSpec("manual/dial-in", "Dialling in",
            "Dialling in means adjusting one variable at a time until the taste is right.", (
        F("Changing one thing", "If a shot runs fast, choose a finer setting; position "
          "{dial} suits most medium roasts."),
        F("Tasting", "Sour and thin means under-extracted; sharp and hollow often means the "
          "dose is too low for the basket.",
          "What does a sour and thin taste mean?", "Sour and thin means under-extracted"),
    )),
    DocSpec("manual/tamping", "Tamping",
            "Even tamping matters more than force.", (
        F("Pressure", "Press with about {kg} kg of force until the coffee bed is level."),
        F("Distribution", "Use a distribution tool or tap the basket twice to settle the bed "
          "before you tamp.", "What should I do before I tamp?",
          "Use a distribution tool or tap the basket twice"),
    )),
    DocSpec("manual/preinfusion", "Preinfusion",
            "Preinfusion wets the puck at low flow before full extraction.", (
        F("Settings", "Preinfusion length is adjustable from 0 to {sec} seconds in the "
          "Brew menu.", "What range can preinfusion length be set to?",
          "from 0 to {sec} seconds"),
        F("When to use it", "Longer preinfusion helps light roasts and reduces channelling in "
          "very fine grinds.", "Which roasts benefit from longer preinfusion?",
          "Longer preinfusion helps light roasts"),
    )),
    DocSpec("manual/steam-wand", "Steam wand",
            "The V2 steam wand swivels 180 degrees and has a two-hole tip.", (
        F("Before and after", "Purge the wand for two seconds before and after texturing."),
        F("Tips", "The two-hole tip is standard; a four-hole tip for larger jugs is sold "
          "separately as part VS-418.",
          "What part number is the four-hole steam tip?", "part VS-418"),
    )),
    DocSpec("manual/milk", "Texturing milk",
            "Microfoam is milk with very small, even bubbles.", (
        F("Ready to texture", "Microfoam for latte art needs the gauge at {bar} bar."),
        F("Technique", "Keep the tip just below the surface for the first five seconds, then "
          "sink it to spin the jug.",
          "Where should the tip sit for the first five seconds?",
          "just below the surface for the first five seconds"),
        F("Alternatives", "Oat milk labelled barista edition foams closest to whole milk.",
          "Which plant milk foams closest to whole milk?",
          "Oat milk labelled barista edition", span_only=True),
    )),
    DocSpec("manual/hot-water", "Hot water outlet",
            "The outlet sits left of the group and draws from the service boiler.", (
        F("Dose", "The outlet dispenses up to {ml} ml per press."),
        F("Temperature", "Outlet water is mixed down to about 85 degrees so it does not "
          "scald.", "What temperature is water from the outlet?", "about 85 degrees"),
    )),
    DocSpec("manual/cleaning-daily", "Daily cleaning",
            "Five minutes at the end of the day keeps the V2 tasting clean.", (
        F("Catch basin", "Empty the catch basin when the red float shows; it holds {tray} ml "
          "of liquid."),
        F("Wiping", "Wipe the group with a damp cloth and run a short flush with the "
          "portafilter out.", "How do I clean the group at the end of the day?",
          "Wipe the group with a damp cloth and run a short flush"),
    )),
    DocSpec("manual/backflush", "Backflushing",
            "Backflushing pushes water back through the three-way valve to clear oils.", (
        F("How often", "Backflush with water daily and with a cleaning tablet every "
          "{weeks} weeks.", "How often should I backflush with a cleaning tablet?",
          "every {weeks} weeks"),
    )),
    DocSpec("manual/descaling", "Descaling",
            "Scale builds up in both boilers, faster with hard water.", (
        F("When", "Descale every {litres} litres when no filter is fitted; the counter is "
          "under Maintenance.", "How often should I descale without a filter?",
          "every {litres} litres when no filter is fitted"),
    )),
    DocSpec("manual/gaskets", "Group gasket",
            "The group gasket seals the portafilter against the group.", (
        F("Replacement", "Replace the group gasket every {months} months."),
        F("Signs of wear", "A gasket that lets the handle swing past six o'clock is worn.",
          "How can I tell the group gasket is worn?",
          "lets the handle swing past six o'clock"),
    )),
    DocSpec("manual/shower-screen", "Shower screen",
            "The shower screen spreads water evenly over the puck.", (
        F("Removing it", "The screen comes off with a single Torx T20 screw.",
          "Which screwdriver removes the shower screen?", "a single Torx T20 screw"),
    )),
    DocSpec("manual/programming", "Programming volumes",
            "Each button can store its own shot volume.", (
        F("Saving a volume", "Hold the two-cup button for three seconds to store a new "
          "volume."),
        F("Resetting", "Holding both cup buttons for ten seconds restores the factory "
          "volumes.", "How do I restore the factory volumes?",
          "Holding both cup buttons for ten seconds"),
    )),
    DocSpec("manual/temperature", "Brew temperature",
            "The V2 uses a PID controller on each boiler.", (
        F("Default", "The brew boiler ships set to {temp} degrees.",
          "What temperature does the brew boiler ship set to?", "{temp} degrees"),
        F("Steam boiler", "The service boiler runs at {temp2} degrees and can be switched "
          "off when only brewing.",
          "Can the service boiler be switched off?", "can be switched off when only brewing"),
    )),
    DocSpec("manual/eco-mode", "Eco mode",
            "Eco mode saves energy between sessions.", (
        F("Standby", "Standby starts after {mins} minutes without a shot."),
        F("Wake", "Any button wakes the V2, and both boilers are ready within six minutes.",
          "How quickly are the boilers ready after standby?", "within six minutes"),
    )),
    DocSpec("manual/specifications", "Specifications",
            "Measurements are for the 230 V model.", (
        F("Size", "The V2 weighs {weight} kg empty."),
        F("Power", "Rated power is {watts} W, and the plug carries a 13 A fuse.",
          "What is the rated power of the V2?", "Rated power is {watts} W"),
        F("Top surface", "Cups on top get to about {deg} degrees."),
    )),
    # --------------------------------------------------------------- support
    DocSpec("support/error-codes", "Error codes",
            "The display shows a code when a sensor reads out of range.", (
        F("E{code}", "Error E{code} means the brew boiler probe is open circuit; switch off "
          "and contact support.", "What does error E{code} mean?",
          "the brew boiler probe is open circuit"),
        F("E09", "E09 means the reservoir is not seated; push it down until it clicks.",
          "What does E09 on the display mean?", "the reservoir is not seated"),
    )),
    DocSpec("support/no-power", "The machine will not turn on",
            "Start with the simplest checks.", (
        F("Checks", "Check the rocker switch at the back, then the fuse in the plug.",
          "My V2 will not turn on, what should I check first?",
          "Check the rocker switch at the back"),
        F("Thermal cutout", "A tripped thermal cutout needs a technician and is covered by "
          "the warranty.", "Is a tripped thermal cutout covered by the warranty?",
          "is covered by the warranty"),
    )),
    DocSpec("support/low-pressure", "Low pressure at the group",
            "Low pressure usually comes from the grind, not the pump.", (
        F("Diagnosis", "Use the blind basket to test: the gauge should climb into the green "
          "zone within five seconds.", "How do I test whether the pump is the problem?",
          "Use the blind basket to test"),
    )),
    DocSpec("support/leaks", "Leaks under the machine",
            "Find where the water comes from before you move the machine.", (
        F("Common sources", "Most leaks are an overfull catch basin or a reservoir valve "
          "with a coffee ground stuck in it.", "What causes most leaks under the V2?",
          "an overfull catch basin or a reservoir valve"),
        F("Internal leaks", "Water under the left foot points to the service boiler relief "
          "valve.", "Water under the left foot means what?",
          "the service boiler relief valve"),
    )),
    DocSpec("support/noisy-pump", "Noisy pump",
            "The vibration pump is loud by design, but rattles are not normal.", (
        F("Rattles", "A rattle that stops when you press the side panel means a loose pump "
          "mount.", "What does a rattle that stops when I press the side panel mean?",
          "a loose pump mount"),
    )),
    DocSpec("support/slow-flow", "Slow or no flow",
            "No flow with a full reservoir is almost always the grind or a blocked screen.", (
        F("Check order", "Try a coarser grind first, then soak the shower screen in cleaner "
          "for {mins} minutes.", "How long should the shower screen soak in cleaner?",
          "soak the shower screen in cleaner for {mins} minutes"),
    )),
    DocSpec("support/sour-shots", "Sour shots",
            "Sourness means the water did not take enough from the coffee.", (
        F("Fixes", "Grind finer, raise the brew temperature by one degree, or extend the "
          "ratio to 1:2.5.", "How do I fix sour shots?",
          "Grind finer, raise the brew temperature by one degree"),
    )),
    DocSpec("support/bitter-shots", "Bitter shots",
            "Bitterness usually means over-extraction or stale oils.", (
        F("Fixes", "Backflush, then grind coarser or drop the temperature by one degree.",
          "What should I try for bitter shots?", "grind coarser or drop the temperature"),
        F("Beans", "Beans more than {days} days past roast taste flat and bitter.",
          "How old can beans be before they taste flat?", "more than {days} days past roast"),
    )),
    DocSpec("support/steam-weak", "Weak steam",
            "Weak steam is usually a blocked tip or a cold service boiler.", (
        F("Blocked tip", "Clear the tip holes with the pin stored under the drip grille.",
          "Where is the pin for clearing the tip holes?", "stored under the drip grille"),
    )),
    DocSpec("support/app-pairing", "Pairing the Verdella app",
            "The app shows shot graphs and pushes firmware updates.", (
        F("Requirements", "Pairing needs Bluetooth 5.0 and the app version 3.2 or later.",
          "What app version is needed for pairing?", "the app version 3.2 or later"),
    )),
    DocSpec("support/firmware-update", "Firmware updates",
            "Updates fix bugs and sometimes add features.", (
        F("Duration", "An update takes about {mins} minutes and the V2 restarts twice.",
          "How long does a firmware update take?", "about {mins} minutes"),
    )),
    DocSpec("support/warranty-claim", "Making a warranty claim",
            "Claims are handled by the regional service centre.", (
        F("What to send", "Send the serial number from under the reservoir and a short "
          "video of the fault.", "What do I send with a warranty claim?",
          "the serial number from under the reservoir and a short video"),
        F("Turnaround", "Repairs take {days} days on average, door to door.",
          "How long do warranty repairs take?", "{days} days on average, door to door"),
    )),
    # ------------------------------------------------------------------- faq
    DocSpec("faq/shipping", "Shipping",
            "Orders leave the warehouse on weekdays.", (
        F("Delivery", "Standard delivery takes three to five working days.",
          "How long does standard delivery take?", "three to five working days"),
    )),
    DocSpec("faq/returns", "Returns",
            "Unused machines can be returned.", (
        F("Window", "You can return an unused V2 within {days} days for a full refund.",
          "How many days do I have to return an unused V2?", "within {days} days"),
        F("Used machines", "A used machine can be returned for store credit after a "
          "cleaning fee.", "Can I return a used machine?",
          "returned for store credit after a cleaning fee"),
    )),
    DocSpec("faq/warranty", "Warranty",
            "The warranty covers manufacturing defects.", (
        F("Length", "The V2 warranty lasts {years} years from delivery and can be extended "
          "by registering within 30 days.", "How long is the V2 warranty?",
          "{years} years from delivery"),
        F("Exclusions", "Scale damage is excluded when the descale counter shows overdue.",
          "Is scale damage covered?", "Scale damage is excluded"),
    )),
    DocSpec("faq/beans", "Choosing beans",
            "Any roast works, but some are easier to start with.", (
        F("Starting out", "Medium roasts from a local roaster are the easiest way to learn "
          "the machine.", "Which roast is easiest to learn on?", "Medium roasts"),
        F("Oily beans", "Very oily dark roasts clog grinders and need more frequent "
          "backflushing.", "Do oily dark roasts cause problems?",
          "need more frequent backflushing"),
    )),
    DocSpec("faq/decaf", "Decaf",
            "Decaffeinated beans have their own quirks.", (
        F("Grind", "Decaffeinated beans need one step finer than regular beans."),
        F("Storage", "Decaffeinated beans stale faster, so buy smaller bags.",
          "Why buy decaf in smaller bags?", "Decaffeinated beans stale faster"),
    )),
    DocSpec("faq/plumbing", "Plumbing in",
            "The V2 can be plumbed to a water line with the direct connect kit.", (
        F("Kit", "The direct connect kit is part VS-220 and fits a 3/8 inch line.",
          "Which kit connects the V2 to a water line?", "part VS-220",
          span_only=False),
    )),
    DocSpec("faq/voltage", "Voltage",
            "Each region gets its own model.", (
        F("Models", "The V2 is sold in 120 V and 230 V versions and the two are not "
          "interchangeable."),
        F("Converters", "Step-up converters are not supported and void the warranty.",
          "Can I use a step-up converter?", "Step-up converters are not supported"),
    )),
    DocSpec("faq/accessories", "Accessories",
            "Accessories are listed on the support store.", (
        F("Bottomless", "A bottomless portafilter is sold as part VS-310 and shows "
          "channelling as it happens.", "What is part VS-310?",
          "A bottomless portafilter", span_only=True),
        F("Scales", "Any scale under 4 cm tall fits on the drip grille.",
          "How tall can a scale be to fit on the grille?", "under 4 cm tall"),
    )),
    DocSpec("faq/capacity", "How many drinks",
            "The V2 is built for homes and small offices.", (
        F("Daily use", "The V2 is rated for {cups} drinks a day.",
          "How many drinks a day is the V2 rated for?", "rated for {cups} drinks a day"),
    )),
    DocSpec("faq/energy", "Energy use",
            "Most energy goes to keeping two boilers hot.", (
        F("Idle", "Idle draw is about 70 W with both boilers on and 4 W in standby.",
          "How much power does the V2 draw in standby?", "4 W in standby"),
    )),
    DocSpec("faq/travel", "Moving and storage",
            "Drain the boilers before transport.", (
        F("Draining", "Run the Drain program under Maintenance before moving the machine "
          "or storing it below freezing.", "What should I run before storing it in the cold?",
          "Run the Drain program under Maintenance"),
    )),
    DocSpec("faq/tablets", "Cleaning tablets",
            "Use tablets made for espresso machines.", (
        F("Which tablets", "Use 2.5 g phosphate-free tablets; dishwasher tablets damage the "
          "valve seals.", "Which cleaning tablets should I use?",
          "2.5 g phosphate-free tablets", span_only=True),
    )),
)

# Planted vocabulary mismatches: (doc slug, fact sentence prefix, lay question, answer).
# The question shares no term with its document; the generator checks that.
VOCAB: tuple[tuple[str, str, str, str], ...] = (
    ("manual/tamping", "Press with about", "How hard do I push down on the grounds?",
     "about {kg} kg of force"),
    ("manual/steam-wand", "Purge the wand", "Do I need to blast the frother pipe briefly "
     "beforehand?", "Purge the wand for two seconds before and after texturing"),
    ("manual/eco-mode", "Standby starts", "When does it go to sleep by itself?",
     "Standby starts after {mins} minutes without a shot"),
    ("manual/water-tank", "The reservoir holds", "How much H2O fits in the jug at the back?",
     "The reservoir holds {litre} litres"),
    ("manual/gaskets", "Replace the group gasket", "When do I swap the rubber ring?",
     "Replace the group gasket every {months} months"),
    ("manual/programming", "Hold the two-cup", "How can I save my own pour amount?",
     "Hold the two-cup button for three seconds"),
    ("manual/specifications", "The V2 weighs", "How heavy is this thing to lift?",
     "The V2 weighs {weight} kg empty"),
    ("manual/hot-water", "The outlet dispenses", "Can I make tea from the little spout, and "
     "how big a serving?", "dispenses up to {ml} ml per press"),
    ("faq/voltage", "The V2 is sold", "Will mine work if I move abroad?",
     "the two are not interchangeable"),
    ("faq/decaf", "Decaffeinated beans need", "Should sleepy-time roasts be milled "
     "differently?", "need one step finer than regular beans"),
)

# Planted split procedures: (doc slug, question, two sentences, then two more after a
# paragraph break). The answer is all four sentences.
SPLIT: tuple[tuple[str, str, tuple[str, str], tuple[str, str]], ...] = (
    ("manual/backflush", "What are the steps to backflush with a cleaning tablet?",
     ("Fit the blind basket and drop one cleaning tablet into it.",
      "Lock the portafilter into the group and start a manual shot."),
     ("Stop the pump after ten seconds and wait while the valve vents the foam.",
      "Repeat the cycle five times, then rinse with five cycles of clean water.")),
    ("manual/descaling", "How do I run the descaling program?",
     ("Empty the reservoir and fill it with one litre of water and one sachet of descaler.",
      "Place a large bowl under the group and another under the steam wand."),
     ("Start the Descale program under Maintenance and leave the machine for forty minutes.",
      "Rinse the reservoir and run two full tanks of clean water through both outlets.")),
    ("manual/gaskets", "How do I fit a new group gasket?",
     ("Switch off the machine and let the group cool for at least an hour.",
      "Lever out the old gasket with a flat screwdriver, working round the edge."),
     ("Press the new gasket in with the bevelled side facing up toward the screen.",
      "Lock an empty portafilter in hard to seat it, then run a flush.")),
    ("manual/shower-screen", "How do I clean the shower screen properly?",
     ("Undo the screw and let the screen and the dispersion plate drop into your hand.",
      "Soak both parts in hot water with half a cleaning tablet for twenty minutes."),
     ("Scrub the mesh with a soft nylon brush and rinse it under the tap.",
      "Refit the plate first, then the screen, and tighten the screw by hand.")),
    ("manual/water-filter", "How do I install the Rivelle cartridge?",
     ("Soak the cartridge as described above and set the date ring to the current month.",
      "Lower it into the reservoir and press it onto the intake until it clicks."),
     ("Open Settings, then Filter, and confirm that a new cartridge is fitted.",
      "Run half a reservoir through the hot water outlet to flush loose carbon.")),
    ("manual/first-setup", "What is the first setup procedure before the first shot?",
     ("Fill the reservoir with fresh water and slide it into place.",
      "Switch on at the back and answer the prompts on the welcome screen."),
     ("Let the machine prime both boilers, which takes about eight minutes.",
      "Run one full reservoir through the group and the outlet before brewing.")),
    ("manual/milk", "What is the full routine for texturing milk?",
     ("Fill the jug to just below the spout and keep the milk cold.",
      "Open the valve fully with the tip just under the surface."),
     ("Stop stretching when the jug feels warm and let the milk spin.",
      "Close the valve before lifting the jug, then tap and swirl it.")),
    ("manual/programming", "How do I program a custom shot volume?",
     ("Lock in a dosed portafilter and put a cup on the scale.",
      "Hold the one-cup button until the display shows Program."),
     ("Press the button again when the cup holds the volume you want.",
      "The display flashes twice to confirm and the volume is saved for that button.")),
    ("support/firmware-update", "What are the steps for a firmware update from the app?",
     ("Open the app, pair the machine and go to Device, then Updates.",
      "Keep the phone within two metres and leave the app in the foreground."),
     ("Tap Install and do not switch off the machine while the bar is filling.",
      "The machine restarts on its own and shows the new version on the display.")),
    ("support/app-pairing", "How do I pair the app with the machine?",
     ("Enable Bluetooth on your phone and open the Verdella app.",
      "On the machine hold the menu button until the pairing icon blinks."),
     ("Pick the machine from the list in the app within one minute.",
      "Type the six-digit code shown on the display to finish pairing.")),
)

# Planted distractors: (expected doc slug, sentence prefix in it, question, answer, three
# phrases the V1 pages repeat, topic slug for those pages). The V2 page shares a few plain
# words with the question.
DISTRACT: tuple[tuple[str, str, str, str, tuple[str, str, str], str], ...] = (
    ("manual/dial-in", "If a shot runs fast",
     "Which grind setting on the burr grinder suits a ristretto shot?",
     "position {dial} suits most medium roasts",
     ("burr grinder", "grind setting", "ristretto shot"), "grinder"),
    ("manual/milk", "Microfoam for latte art",
     "What steam boiler pressure do I need for latte art?",
     "needs the gauge at {bar} bar",
     ("steam wand", "steam boiler pressure", "latte art"), "steam-pressure"),
    ("manual/first-setup", "During first setup",
     "What water hardness level should the filter cartridge be set to?",
     "set the level to {hard} on the menu",
     ("filter cartridge", "water hardness level", "hardness test"), "water-hardness"),
    ("manual/pulling-shots", "A full extraction",
     "What pump pressure does the brew gauge show at full extraction?",
     "shows about {pbar} on the dial",
     ("brew pressure gauge", "pump pressure", "full extraction"), "pump-pressure"),
    ("manual/cleaning-daily", "Empty the catch basin",
     "How much liquid does the drip tray hold before the float pops up?",
     "it holds {tray} ml of liquid",
     ("drip tray", "drip tray float", "liquid level"), "drip-tray"),
    ("manual/specifications", "Cups on top",
     "How warm does the cup warmer tray get on top?",
     "about {deg} degrees",
     ("cup warmer tray", "cup warmer", "warm cup on top"), "cup-warmer"),
)

# Rephrased questions: the same fact asked in other words, one or two key terms kept, so
# some configs find them and some do not. Tagged "rephrased".
ALSO: dict[str, tuple[str, ...]] = {
    "What size is the milk jug included in the box?": ("How big is the jug that comes with it?",),
    "Why should I keep the foam inserts from the packaging?": (
        "Do I need the foam inserts if I send it in for repair?",),
    "How much clearance does the V2 need above it?": (
        "How much space above the V2 for the vents?",),
    "Where do I change the display language later?": (
        "How do I switch the language of the display?",),
    "What does the blue drop on the display mean?": ("Why is there a blue drop icon?",),
    "How often should the Rivelle cartridge be replaced?": (
        "When is a new Rivelle cartridge due?",),
    "How long do I soak a new Rivelle cartridge?": (
        "Do new cartridges need soaking in water first?",),
    "What is the starting recipe for a double espresso?": (
        "How many grams of coffee in and espresso out to start?",
        "Starting recipe for espresso?"),
    "When does the shot timer freeze?": ("Why does the timer keep going after the pump stops?",),
    "What does a sour and thin taste mean?": ("My espresso tastes sour and thin, why?",),
    "What should I do before I tamp?": ("How do I settle the bed before tamping?",),
    "What range can preinfusion length be set to?": ("How long can preinfusion be?",),
    "Which roasts benefit from longer preinfusion?": (
        "Is longer preinfusion good for light roasts?",),
    "What part number is the four-hole steam tip?": ("Is there a four-hole tip for bigger jugs?",),
    "Where should the tip sit for the first five seconds?": (
        "How deep should the tip sit at first?",),
    "What temperature is water from the outlet?": ("How hot is the outlet water?",),
    "How do I clean the group at the end of the day?": ("Daily group cleaning steps?",),
    "How often should I backflush with a cleaning tablet?": (
        "How many weeks between tablet backflushes?",),
    "How often should I descale without a filter?": (
        "When is descaling due if no filter is fitted?",),
    "How can I tell the group gasket is worn?": ("Signs that the gasket is worn out?",),
    "Which screwdriver removes the shower screen?": ("What screw holds the shower screen?",),
    "How do I restore the factory volumes?": ("Reset shot volumes to factory settings?",),
    "What temperature does the brew boiler ship set to?": (
        "Default brew temperature out of the box?",),
    "Can the service boiler be switched off?": (
        "Can I turn off the service boiler when only brewing?",),
    "How quickly are the boilers ready after standby?": (
        "How long do the boilers take to be ready?",),
    "What is the rated power of the V2?": ("How much power is the V2 rated at?",),
    "What does error E{code} mean?": ("The screen says E{code}, is that serious?",),
    "Is a tripped thermal cutout covered by the warranty?": (
        "Who pays to fix a tripped thermal cutout?",),
    "What does a rattle that stops when I press the side panel mean?": (
        "Why does the pump rattle?",),
    "What does E09 on the display mean?": ("Display shows E09, what do I do?",),
    "My V2 will not turn on, what should I check first?": (
        "Nothing happens at the rocker switch, help?",),
    "How do I test whether the pump is the problem?": ("Is my pump weak? How do I test it?",),
    "What causes most leaks under the V2?": ("Why is water leaking under the machine?",),
    "How long should the shower screen soak in cleaner?": ("No flow from the group, what now?",),
    "How do I fix sour shots?": ("Shots taste sour, what should I change?",),
    "What should I try for bitter shots?": ("How do I make shots less bitter?",),
    "How old can beans be before they taste flat?": ("Do old beans taste flat?",),
    "Where is the pin for clearing the tip holes?": ("How do I unblock the tip holes?",),
    "What app version is needed for pairing?": ("Which version of the app works for pairing?",),
    "How long does a firmware update take?": ("How many minutes for an update?",),
    "What do I send with a warranty claim?": ("What does a warranty claim need from me?",),
    "How long do warranty repairs take?": ("How many days for a repair under warranty?",),
    "How long does standard delivery take?": ("When will my order arrive?",),
    "How many days do I have to return an unused V2?": (
        "What is the return window for unused machines?",),
    "How long is the V2 warranty?": ("How many years of warranty?",),
    "Is scale damage covered?": ("Does the warranty cover scale damage?",),
    "Which roast is easiest to learn on?": ("Best beans for a beginner?",),
    "Which kit connects the V2 to a water line?": ("Can I plumb the V2 into a water line?",),
    "Can I use a step-up converter?": ("Will a voltage converter work?",),
    "How tall can a scale be to fit on the grille?": ("Will my scale fit on the drip grille?",),
    "How many drinks a day is the V2 rated for?": ("Is the V2 fine for a small office?",),
    "How much power does the V2 draw in standby?": ("What is the idle and standby draw?",),
}

LEGACY = (
    "On the V1, the {a} and the {b} are linked, so change one at a time.",
    "The V1 {a} was designed before the {c} became popular, and it shows.",
    "Check the {b} on the V1 before every {c}.",
    "A worn {a} drifts, and the {b} you set last week may not hold for a {c}.",
    "Most V1 owners find the {b} for a {c} by trial, one small step at a time.",
    "Write down the {b} that works, because the V1 {a} has no memory.",
    "If the {c} still disappoints, reset the {b} and run the {a} empty.",
    "The factory {b} for the V1 {a} is printed on the label inside the lid.",
)
FORUM = (
    "Anyone else fighting the {a} on their V1 to get a decent {c}?",
    "Same here, I spent a week on the {b} and the {a} still wanders.",
    "What worked for me: lock the {b}, then judge the {c} by taste.",
    "My V1 {a} needed a new part before the {b} would hold.",
    "Old forum tip: the {b} on the V1 {a} uses a different scale.",
    "Thanks, that fixed my {c} and the {a} behaves now.",
)
SERVICE = (
    "Service note for V1 units: the {a} can lose calibration after heavy use.",
    "Symptoms are a {b} that reads wrong and a {c} that comes out uneven.",
    "Recalibrate the {a}, then confirm the {b} with a test {c}.",
    "This note covers the V1 {a} only; it does not apply to the {c} on later models.",
)

# General care sentences used to vary page lengths. Drawn per page by the seeded RNG,
# skipping any that would share a term with a planted vocabulary question on that page.
FILLER = (
    "Always switch the machine off at the wall before opening any panel.",
    "Fresh water tastes better than water left standing for days.",
    "The display dims after a minute of inactivity to save energy.",
    "Use only parts supplied by Verdella or an authorised dealer.",
    "Small changes are easier to judge than large ones.",
    "Keep a notebook of settings that you liked.",
    "The stainless panels clean up with a soft cloth and mild soap.",
    "Avoid abrasive pads on the display glass.",
    "Most adjustments are reached from the Settings menu.",
    "A quick flush between shots keeps flavours from mixing.",
    "Steam and hot water surfaces stay hot for a while after use.",
    "Children should not use the machine without supervision.",
    "The manual uses metric units throughout.",
    "Firmware updates may change menu names slightly.",
    "Contact support if a symptom returns after these steps.",
    "Record the serial number somewhere safe.",
    "Room temperature affects warm-up times a little.",
    "A level counter keeps the reservoir valve sealing evenly.",
)



@dataclass
class Built:
    docs: dict[str, str]
    questions: list[dict[str, object]]
    planted: dict[str, list[str]] = field(default_factory=dict)


def fill(template: str, values: dict[str, str]) -> str:
    return template.format(**values) if "{" in template else template


def draw(rng: random.Random, *templates: str) -> dict[str, str]:
    names = sorted({n for t in templates for n in VALUES if "{" + n + "}" in t})
    return {n: rng.choice(VALUES[n]) for n in names}


def render(title: str, paragraphs: list[tuple[str | None, str]]) -> str:
    out = [f"# {title}", ""]
    last = None
    for heading, para in paragraphs:
        if heading and heading != last:
            out += [f"## {heading}", ""]
            last = heading
        out += [para, ""]
    return "\n".join(out).rstrip() + "\n"


def contained(text: str, span: str) -> bool:
    """Whether any demo chunker keeps the whole span in one chunk."""
    for spec in DEMO_CHUNKERS:
        for a, b in ranges(spec, text):
            if contains_span(text[a:b], span):
                return True
    return False


def build(seed: int = SEED) -> Built:
    rng = random.Random(seed)
    vocab_for = {v[0]: v for v in VOCAB}
    split_for = {s[0]: s for s in SPLIT}
    distract_for = {d[0]: d for d in DISTRACT}
    banned: dict[str, set[str]] = {}
    for slug, _, q, _ in VOCAB:
        banned.setdefault(slug, set()).update(terms(q))
    for slug, _, _, _, phrases, _ in DISTRACT:
        for p in phrases:
            banned.setdefault(slug, set()).update(terms(p))
    docs: dict[str, str] = {}
    questions: list[dict[str, object]] = []
    planted: dict[str, list[str]] = {"vocabulary": [], "split": [], "distractor": []}
    pending: list[tuple[str, dict[str, object]]] = []

    def ask(kind: str, row: dict[str, object]) -> None:
        pending.append((kind, row))

    for spec in DOCS:
        section = spec.slug.split("/")[0]
        pool = [f for f in FILLER if not set(terms(f)) & banned.get(spec.slug, set())]
        paragraphs: list[tuple[str | None, str]] = []
        intro = spec.intro
        extra = rng.sample(pool, 2)
        paragraphs.append((None, f"{intro} {extra[0]}"))
        for fact in spec.facts:
            vals = draw(rng, fact.sentence)
            sentence = fill(fact.sentence, vals)
            body = sentence
            if rng.random() < 0.5:
                body += " " + rng.choice(pool)
            paragraphs.append((fill(fact.heading, vals), body))
            if fact.question:
                assert fact.answer is not None
                answer = fill(fact.answer, vals)
                assert answer in sentence, (spec.slug, answer)
                row: dict[str, object] = {"question": fill(fact.question, vals),
                                          "answer": answer, "tags": [section]}
                if fact.span_only:
                    row["tags"] = ["span-only"]
                else:
                    row["expected_docs"] = [spec.slug]
                ask("regular", row)
                for alt in ALSO.get(fact.question, ()):
                    ask("regular", {**row, "question": fill(alt, vals),
                                    "tags": [*row["tags"], "rephrased"]})  # type: ignore[list-item]
            v = vocab_for.get(spec.slug)
            if v and sentence.startswith(v[1]):
                ask("vocabulary", {"question": v[2], "expected_docs": [spec.slug],
                                       "answer": fill(v[3], vals), "tags": [section]})
            d = distract_for.get(spec.slug)
            if d and sentence.startswith(d[1]):
                ask("distractor", {"question": d[2], "expected_docs": [spec.slug],
                                   "answer": fill(d[3], vals), "tags": [section]})
        paragraphs.append((None, extra[1]))
        s = split_for.get(spec.slug)
        if s:
            text = place_split(spec.title, paragraphs, s, pool, rng)
            ask("split", {"question": s[1], "expected_docs": [spec.slug],
                          "answer": " ".join(s[2] + s[3]), "tags": [section]})
        else:
            text = render(spec.title, paragraphs)
        docs[spec.slug] = text

    for _, _, _, _, (a, b, c), topic in DISTRACT:
        names = {"a": a, "b": b, "c": c}
        legacy = [t.format(**names) for t in LEGACY]
        forum = [t.format(**names) for t in FORUM]
        service = [t.format(**names) for t in SERVICE]
        docs[f"legacy-v1/{topic}"] = render(
            f"Verdella V1 manual (archived): {b}",
            [(None, " ".join(legacy[i:i + 2])) for i in range(0, len(legacy), 2)])
        docs[f"community/{topic}"] = render(
            f"Forum thread: V1 {a} and {c}",
            [(None, " ".join(forum[i:i + 2])) for i in range(0, len(forum), 2)])
        docs[f"service-notes/{topic}"] = render(
            f"Service note: V1 {a}",
            [(None, " ".join(service[i:i + 2])) for i in range(0, len(service), 2)])

    # multi-document questions: either page answers, so recall rewards finding both
    multi = (
        ("How often do I backflush and how often do I descale?",
         ["manual/backflush", "manual/descaling"]),
        ("What maintenance does the Rivelle filter and the group gasket need?",
         ["manual/water-filter", "manual/gaskets"]),
        ("Sour or bitter shots: what are the fixes?",
         ["support/sour-shots", "support/bitter-shots"]),
        ("Which parts are sold separately, like the four-hole tip or the direct connect kit?",
         ["manual/steam-wand", "faq/plumbing"]),
        ("Tell me about warranty length and how to make a warranty claim.",
         ["faq/warranty", "support/warranty-claim"]),
        ("What are the standby power draw and the eco mode wake time?",
         ["faq/energy", "manual/eco-mode"]),
        ("How do the brew boiler and service boiler temperatures compare?",
         ["manual/temperature", "manual/hot-water"]),
        ("What leaks and rattles should I worry about?",
         ["support/leaks", "support/noisy-pump"]),
        ("How do I return a machine and how long does shipping take?",
         ["faq/returns", "faq/shipping"]),
        ("What do I check for weak steam and for slow flow?",
         ["support/steam-weak", "support/slow-flow"]),
    )
    for q, expected in multi:
        ask("regular", {"question": q, "expected_docs": expected, "tags": ["multi-doc"]})

    order = list(range(len(pending)))
    rng.shuffle(order)
    for n, i in enumerate(order, 1):
        kind, row = pending[i]
        qid = f"q{n:03d}"
        questions.append({"id": qid, **row})
        if kind in planted:
            planted[kind].append(qid)
    questions.sort(key=lambda r: str(r["id"]))
    for k in planted:
        planted[k].sort()
    check(docs, questions, planted)
    return Built(docs, questions, planted)


def place_split(title: str, paragraphs: list[tuple[str | None, str]],
                s: tuple[str, str, tuple[str, str], tuple[str, str]], pool: list[str],
                rng: random.Random) -> str:
    """Append the procedure, then pad the page before it until no demo chunker holds it."""
    span = " ".join(s[2] + s[3])
    pads: list[str] = []
    for _ in range(60):
        body = list(paragraphs)
        if pads:
            body.insert(1, (None, " ".join(pads)))
        body += [("Procedure", " ".join(s[2])), ("Procedure", " ".join(s[3]))]
        text = render(title, body)
        if not contained(text, span):
            return text
        pads.append(rng.choice(pool))
    raise AssertionError(f"could not place the split procedure in {title}")


def check(docs: dict[str, str], questions: list[dict[str, object]],
          planted: dict[str, list[str]]) -> None:
    """The planted truths hold by construction; fail loudly if an edit breaks one."""
    by_id = {str(q["id"]): q for q in questions}
    for qid in planted["vocabulary"]:
        q = by_id[qid]
        (slug,) = q["expected_docs"]  # type: ignore[misc]
        shared = set(terms(str(q["question"]))) & set(terms(docs[slug]))
        assert not shared, (qid, slug, shared)
    for qid in planted["split"]:
        q = by_id[qid]
        (slug,) = q["expected_docs"]  # type: ignore[misc]
        assert contains_span(docs[slug], str(q["answer"])), qid
        assert not contained(docs[slug], str(q["answer"])), qid
    for q in questions:
        if q.get("answer") is not None:
            pool = [docs[d] for d in q.get("expected_docs", [])] or list(docs.values())  # type: ignore[attr-defined]
            assert any(contains_span(t, str(q["answer"])) for t in pool), q["id"]
            if "expected_docs" not in q:
                hits = [t for t in docs.values() if contains_span(t, str(q["answer"]))]
                assert len(hits) == 1, q["id"]


def generate(out: str | Path, seed: int = SEED) -> Built:
    """Write docs/, questions.jsonl, rag-eval.toml and planted.json under out."""
    root = Path(out)
    b = build(seed)
    docs_dir = root / "docs"
    wanted = {f"{slug}.md" for slug in b.docs}
    if docs_dir.is_dir():
        stray = sorted(p.relative_to(docs_dir).as_posix() for p in docs_dir.rglob("*")
                       if p.is_file() and p.relative_to(docs_dir).as_posix() not in wanted)
        if stray:
            raise InputError(f"{docs_dir} already holds other files ({stray[0]}); "
                             "pick an empty folder for the demo")
    for slug, text in b.docs.items():
        p = docs_dir / f"{slug}.md"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(text.encode("utf-8"))
    keys = ("id", "question", "expected_docs", "answer", "tags")
    lines = [json.dumps({k: q[k] for k in keys if k in q}, ensure_ascii=False)
             for q in b.questions]
    (root / "questions.jsonl").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    (root / "rag-eval.toml").write_bytes(DEMO_TOML.encode("utf-8"))
    note = {"seed": seed, "note": "Questions planted to fail in every lexical config, by "
            "cause. rag-eval does not read this file; the tests compare it with the report.",
            **b.planted}
    (root / "planted.json").write_bytes((json.dumps(note, indent=2) + "\n").encode("utf-8"))
    return b
