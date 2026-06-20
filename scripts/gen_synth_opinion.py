import pandas as pd
import os

posts = [
    # indie
    "Honestly Beach House are overrated. Every album is fine but none of it deserves the hype it gets, change my mind.",
    "Arcade Fire's Funeral is wildly overrated and I'll never understand the worship around it.",
    "Vampire Weekend's first album is still their best and nothing since has come close.",
    "The National are the most boring band to ever get this much critical praise.",
    "Sufjan's Carrie & Lowell is overrated, Illinois is the only thing of his worth keeping.",
    "Mitski is the most overhyped indie artist of the decade, full stop.",
    "Fleet Foxes peaked on the debut and everything after is just diminishing returns.",
    "Phoebe Bridgers is mid and people only act like she's a genius because it's the cool thing to say.",
    "Big Thief are good but nowhere near the second coming everyone treats them as.",
    "Real Estate's Atlas is their best record and it's not close.",
    "Alvvays are easily the best indie pop band going right now, no contest.",
    "Bon Iver lost the plot after For Emma and I'm tired of pretending otherwise.",
    "Wilco's Yankee Hotel Foxtrot is overrated dad-rock and I said what I said.",
    "Pavement are the most overrated band in the entire 90s indie canon.",
    "Japanese Breakfast is just okay, the praise is way out of proportion.",
    # hip-hop
    "Kendrick's To Pimp a Butterfly is overrated and good kid m.A.A.d city is the actual masterpiece.",
    "Drake hasn't made a genuinely great album in years, everything now is just mid.",
    "Tyler's Igor is his best project and nothing in his catalog touches it.",
    "MF DOOM is the most overrated rapper of all time and the cult around him proves it.",
    "Kanye peaked with My Beautiful Dark Twisted Fantasy and it's been downhill since.",
    "Nas is overrated, Illmatic was a fluke and the rest of his run is forgettable.",
    "J. Cole is the most boring big rapper alive, period.",
    "Travis Scott is style over substance and Astroworld is hollow.",
    "Earl Sweatshirt's Some Rap Songs is the best rap album of its era, easily.",
    "Lil Wayne is overrated and Tha Carter III did not deserve the hype.",
    "Kendrick is the best rapper alive and it's genuinely not even a debate anymore.",
    "Future is mid and the idea that he's some genre-defining genius is laughable.",
    "Outkast's Aquemini is better than every Kendrick album and nobody wants to admit it.",
    # jazz
    "Kind of Blue is the most overrated jazz album ever made, people just say they love it.",
    "Coltrane's A Love Supreme is his best and nothing else of his comes close.",
    "Kamasi Washington is overrated and The Epic is bloated and underwhelming.",
    "Bitches Brew is overrated and I'll take any of Miles' 60s quintet stuff over it any day.",
    "Bill Evans is the most overrated jazz pianist and I'm not sorry for saying it.",
    "Esperanza Spalding is the best living jazz musician, full stop.",
    "Brad Mehldau is mid and the hype around him baffles me.",
    "Mingus' The Black Saint and the Sinner Lady is the greatest jazz album ever, no debate.",
    # electronic
    "Aphex Twin is overrated and most of his catalog is unlistenable noise that people pretend to enjoy.",
    "Daft Punk's Discovery is their best and Random Access Memories is overrated.",
    "Burial's Untrue is the best electronic album of the century and it's not close.",
    "Boards of Canada are overrated, it's just vibes and nostalgia with nothing underneath.",
    "Four Tet hasn't made a great record in ages, the recent stuff is all mid.",
    "Skrillex is more talented than every snobby producer who looks down on him, easily.",
    "Jamie xx is overrated and In Colour does not deserve its reputation.",
    "Fred again is the most overhyped electronic artist right now and it's not close.",
    "SOPHIE was the most important electronic producer of the 2010s, full stop.",
    # metal
    "Metallica's Master of Puppets is overrated and Ride the Lightning is the better record.",
    "Tool are the most overrated band in metal and their fans are insufferable about it.",
    "Slipknot are mid and never made a single album worth defending.",
    "Gojira are the best modern metal band and nothing else comes close.",
    "Opeth's Blackwater Park is overrated and they were better once they went prog.",
    "Deafheaven are overhyped and Sunbather does not deserve the praise it got.",
    "Black Sabbath's Paranoid is overrated, Master of Reality is the real peak.",
    "Mastodon's Crack the Skye is their best album and it's not close.",
    # pop
    "Taylor Swift's 1989 is overrated and Red is the only album of hers that holds up.",
    "Lorde's Melodrama is overrated and her debut is the only thing she's done that matters.",
    "Olivia Rodrigo is mid and the hype is purely manufactured.",
    "Beyonce's Lemonade is overrated and people are afraid to say it.",
    "Ariana Grande is the best pure vocalist in pop right now, full stop.",
    "Dua Lipa is overrated and Future Nostalgia is style with no staying power.",
    "Carly Rae Jepsen's Emotion is the best pop album of the 2010s and it's not close.",
    "Harry Styles is overrated and only gets praise because of who his fans are.",
    "Charli XCX's Brat is overrated and people only hyped it because it was a moment.",
    "Robyn's Body Talk is the greatest pop record ever and I won't hear otherwise.",
    # classical / other
    "Beethoven's 9th is the most overrated piece in the entire classical canon.",
    "Mozart is overrated and Bach is the only composer of that era worth the worship.",
    "Philip Glass is overrated and most of his work is just the same idea repeated.",
    "Rachmaninoff's 2nd piano concerto is the most beautiful thing ever written, no debate.",
    "Stravinsky's Rite of Spring is overrated and only gets praised for being shocking.",
    "Max Richter is the best living composer and nobody comes close.",
    # mixed / misc
    "Radiohead's In Rainbows is overrated and Kid A is the only album of theirs that matters.",
    "The Smiths are overrated and the whole legend around them is bigger than the music.",
    "Joy Division are overrated and New Order were always the better band.",
    "Fleetwood Mac's Rumours is overrated and Tusk is the actually great one.",
    "My Bloody Valentine's Loveless is overrated and the hype completely outpaces the music.",
    "The Velvet Underground are the most overrated band in rock history, hands down.",
    "Talking Heads' Remain in Light is overrated and Fear of Music is the better album.",
    "Nirvana are overrated and In Utero is the only thing of theirs that holds up.",
    "Steely Dan's Aja is the best produced album ever made and it's not even a debate.",
    "Frank Ocean's Blonde is overrated and Channel Orange is the superior record by a mile.",
    "D'Angelo's Voodoo is the greatest R&B album of all time, full stop, no argument.",
]

assert len(posts) == 80, f"expected 80, got {len(posts)}"
assert len(set(posts)) == 80, "duplicates found"

df = pd.DataFrame({"text": posts, "label": "opinion", "notes": "synthetic"})
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = os.path.join(_PROJECT_ROOT, "data", "synth_opinion.csv")
df.to_csv(out, index=False)
print("rows", len(df))
print(df.columns.tolist())
