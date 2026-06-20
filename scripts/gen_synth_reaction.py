import pandas as pd
import os

posts = [
    # live show reactions
    "just got home from the Black Country, New Road show and my hands are still shaking. when the strings came in on the new one i full on started crying in front of strangers. cannot form sentences rn.",
    "saw Godspeed last night and during the crescendo of the closer i swear the whole floor was vibrating. i forgot to breathe. walked out into the cold completely hollowed out in the best way.",
    "THEY PLAYED THE DEEP CUT. i screamed so loud my voice is gone today. been waiting six years to hear it live and i absolutely lost it the second the bassline hit.",
    "front row at the Phoebe show and she made eye contact during the bridge and i swear my soul left my body. still shaking three hours later.",
    "the Fela tribute band tonight got the whole room moving and i did not stop dancing for two straight hours, drenched in sweat, biggest grin of my life. my legs are jelly.",
    "watched a tiny jazz trio in a basement bar tonight and the drummer did this thing during the solo and the whole room gasped at once. goosebumps everywhere. magic.",
    "the encore tonight, just her and a piano, no mic, whole crowd dead silent. i was openly weeping and so was the guy next to me. don't know what just happened to me.",
    "metal show last night, during the breakdown the pit opened up and i got swept in and honestly i have never felt more alive. ears ringing, knuckles bruised, heart full.",
    "the trumpet player held one note for what felt like a full minute at the show tonight and i got chills down both arms. i had to sit down after.",
    "they closed with the slow one and lit the whole venue with phone lights and i just stood there with tears running down my face like an idiot. unreal night.",

    # fresh release / single drop
    "new single dropped at midnight and i've already played it fourteen times. the way the beat switches at the two minute mark short-circuits something in my brain. send help.",
    "the album leaked early and i'm on track seven and i have not stopped crying since track four. who let them do this to me on a tuesday.",
    "OK the bridge on the new one. THE BRIDGE. i had to pull my car over. just sat in the parking lot staring at nothing.",
    "been refreshing all morning and it FINALLY came out and i'm shaking, the harmonies on the opener gave me actual chills, on repeat for the foreseeable future.",
    "the surprise EP just dropped with zero warning and i screamed in my kitchen. already obsessed with the second track, can't stop humming it.",
    "first listen to the new record done and i'm just sitting in silence now. that ending. no words. need to go for a walk and process.",
    "the way the drop hits on this new house track, i felt it in my sternum the first time. immediately played it again at full volume. neighbors hate me now.",
    "midnight release and i'm already ugly crying to the closing track. the strings at the end? absolutely demolished. goodnight i'm done.",
    "new drill track just dropped and the beat is so nasty i had to stand up and pace around the room. cannot sit still. it's on loop now.",
    "heard the snippet they teased and now i CANNOT wait, i've watched the fifteen seconds like forty times, i'm vibrating with anticipation.",

    # music news
    "wait WHAT they're getting back together?? i just saw the announcement and screamed in the middle of the library. twelve years i've been waiting. i'm not okay.",
    "NOOO not the breakup announcement. i refuse. i'm sitting here staring at the post like maybe it'll change if i read it again. devastated.",
    "they just announced the reunion tour and i burst into tears at my desk. my coworkers think something's wrong. nothing's wrong. everything is perfect.",
    "just saw the news that he passed and i had to leave the room. been playing his records all morning with a lump in my throat. what a loss.",
    "THE COLLAB IS REAL. it's actually happening. i've been screaming into a pillow for ten minutes. the two of them on one track. i can't.",
    "they announced the remaster of the album that raised me and i'm getting emotional already. just the cover art alone made me tear up.",
    "tickets go on sale tomorrow and i have not slept, my heart is pounding, i've never wanted anything this badly in my entire life.",
    "saw the festival lineup drop and let out a sound i didn't know i could make. all my favorites on the same poster. dreaming come true.",

    # rediscovery / nostalgia in the moment
    "put on an album i hadn't heard since high school and the second the first chord hit i was seventeen again, crying in my childhood bedroom. time travel is real.",
    "shuffle just hit a song i forgot existed and i had to stop walking. instant full-body chills. forgot how much this one wrecks me.",
    "found my old burned CD in a drawer and put it on and oh my god the nostalgia is hitting like a truck. i'm a puddle on the floor.",
    "heard the opening drum fill of a song from my childhood in a grocery store and just froze in the cereal aisle with tears welling up. embarrassing. worth it.",

    # specific technique as cause of feeling (still reaction)
    "the way the vocals get buried under the synth wash on the second chorus of this track, i felt it in my chest and had to replay it five times in a row. obsessed.",
    "that key change in the final chorus hit me like a physical wave, i actually gasped out loud on the bus. people stared. didn't care.",
    "the bass slides in right before the beat drops and every single time my stomach does a little flip. been looping just those eight seconds all afternoon.",
    "the drummer drops out completely for two bars and when it comes back in i get chills EVERY time, no exceptions, my whole body reacts.",
    "the way the reverb tail on the last note just hangs there and decays into nothing, i held my breath the whole time. couldn't move after.",
    "she lets her voice crack on the last 'i'm sorry' and i lose it every single time. just lost it again. for like the thirtieth time today.",
    "the horns come in two minutes into the track and i swear my heart rate spikes. played it on the walk home and grinned the whole way.",
    "the sample flips at the halfway point and i made an audible 'oh' the first time, then played it back immediately to feel it again.",

    # short one-liners
    "this song has been on repeat for nine hours straight and i have no plans to stop. help.",
    "chills. full body chills. that's the whole post.",
    "currently sobbing to a saxophone solo at 2am and i regret nothing.",
    "obsessed obsessed obsessed cannot stop playing this.",
    "the new one just came on and i gasped out loud at my desk.",
    "this beat made me get up and dance alone in my room like a maniac. no notes, just joy.",
    "i have listened to this one song eleven times today and i am not done.",
    "screaming. crying. the bridge. that's it that's the post.",
    "put this album on and immediately got goosebumps from the first note. wow.",
    "this track is doing things to my brain chemistry and i'm just letting it.",

    # genre variety - classical
    "heard the second movement live with a full orchestra tonight and during the swell i felt tears just streaming, couldn't stop them, didn't want to.",
    "the cello entry in this piece always makes my breath catch and tonight it absolutely wrecked me. sat in the dark for an hour after.",
    "the timpani roll into the final chord shook the whole hall and i got chills from my scalp to my toes. i was trembling when the lights came up.",

    # electronic / dance
    "four hours deep in this set and when the kick finally dropped after that long build the whole crowd lost it and so did i. transcendent. i blacked out from joy.",
    "this ambient record came on as the sun was setting and i just laid on the floor and felt my whole chest unclench. needed that more than i knew.",
    "the acid line on this track is melting my brain in the best way, been swaying in my chair for twenty minutes with my eyes closed.",

    # hip-hop
    "the third verse on this just came in and the way he switches the flow made me rewind it instantly. goosebumps. the man cannot miss.",
    "the beat on this is so dusty and warm it makes me feel like i'm wrapped in a blanket. been nodding along for an hour, completely zoned out.",
    "she comes in on the second half and the energy shift made me stand straight up out of my chair. had to play it again. and again.",

    # metal / heavy
    "the riff at the two minute mark is so heavy i felt it rearrange my organs. immediately headbanged so hard my neck hurts now. worth it.",
    "the clean vocals break through after all that screaming and it hit me so hard i got chills, played that transition ten times in a row.",
    "doom record on full volume in the dark and i can feel the low end in my teeth. completely hypnotized. lost all sense of time.",

    # pop
    "the pre-chorus builds and builds and when it finally releases i throw my arms up every single time like i'm at a stadium alone in my kitchen.",
    "this glittery little pop song just made me grin so hard my face hurts. been on repeat since breakfast. pure serotonin.",
    "the post-chorus 'oohs' are stuck in my head and i'm not even mad, i've been humming them all day with a stupid smile on my face.",

    # jazz / soul
    "the way the piano trio breathes together on this live recording, i kept holding my breath with them. completely lost track of time. mesmerized.",
    "this soul ballad came on and the singer's run at the end made me put my hand over my heart like an old lady. floored.",
    "the upright bass solo on this track is so warm and round i could cry, actually i think i did a little, on repeat all evening.",

    # more live / festival
    "sun went down during their set and they opened with the slow burner and the whole field went quiet and i just stood there with chills covering my arms.",
    "the singalong during the final chorus tonight had me bawling, thousands of voices at once, i've never felt so connected to a room of strangers in my life.",
    "drove four hours for this show and the second they hit the first note i knew it was worth every mile. couldn't stop smiling the whole set.",

    # discovery
    "stumbled on this random album from the 70s and three tracks in i had to text everyone i know. haven't stopped playing it. where has this been all my life.",
    "a friend sent me one song with no context and now it's an hour later and i'm deep in the discography with tears in my eyes. what have you done to me.",
    "the algorithm finally did something right and served me this track and the chorus hit and i just sat there mouth open. instantly added to every playlist.",

    # misc emotional
    "played this at my grandmother's service today and i can't hear it now without completely falling apart. just fell apart again. that's all.",
    "this came on during the drive home as it started raining and the timing was so perfect i had to grip the wheel and just let the tears come.",
    "couldn't sleep so i put this on at 3am and the second the strings swelled i felt this huge wave of something and just let myself cry it out. better now.",
    "first dance song from my wedding came on shuffle and i grabbed my partner and we slow danced in the kitchen and both got misty. on repeat now.",
    "the choir comes in out of nowhere on the last chorus and my arms erupted in goosebumps, i actually said 'oh my god' out loud to an empty room.",
    "this synthpop track from the 80s came on and i felt this rush of pure joy and started bouncing around the apartment, can't remember the last time a song made me this giddy.",
]

assert len(posts) == 80, f"expected 80, got {len(posts)}"
# ensure no near-duplicate exact strings
assert len(set(posts)) == 80, "duplicates found"

df = pd.DataFrame({"text": posts, "label": "reaction", "notes": "synthetic"})
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = os.path.join(_PROJECT_ROOT, "data", "synth_reaction.csv")
df.to_csv(out, index=False)
print("rows", len(df), "->", out)
