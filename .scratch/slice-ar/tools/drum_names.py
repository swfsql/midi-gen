# Corpus drum keys (copy of DRUM_KEYS in src/song/instruments/mod.rs) and GM names. Throwaway.
DRUM_KEYS = [26, 27, 28, 29, 31, 33, 34] + list(range(35, 88)) + [89, 90, 91, 96, 108]
GM_NAMES = {
    26: "finger snap (GS)", 27: "high Q", 28: "slap", 29: "scratch push", 31: "sticks",
    33: "metronome click", 34: "metronome bell", 35: "acoustic bass drum", 36: "bass drum 1",
    37: "side stick", 38: "acoustic snare", 39: "hand clap", 40: "electric snare",
    41: "low floor tom", 42: "closed hi-hat", 43: "high floor tom", 44: "pedal hi-hat",
    45: "low tom", 46: "open hi-hat", 47: "low-mid tom", 48: "hi-mid tom", 49: "crash cymbal 1",
    50: "high tom", 51: "ride cymbal 1", 52: "chinese cymbal", 53: "ride bell", 54: "tambourine",
    55: "splash cymbal", 56: "cowbell", 57: "crash cymbal 2", 58: "vibraslap", 59: "ride cymbal 2",
    60: "hi bongo", 61: "low bongo", 62: "mute hi conga", 63: "open hi conga", 64: "low conga",
    65: "high timbale", 66: "low timbale", 67: "high agogo", 68: "low agogo", 69: "cabasa",
    70: "maracas", 71: "short whistle", 72: "long whistle", 73: "short guiro", 74: "long guiro",
    75: "claves", 76: "hi wood block", 77: "low wood block", 78: "mute cuica", 79: "open cuica",
    80: "mute triangle", 81: "open triangle", 82: "shaker", 83: "jingle bell", 84: "bell tree",
    85: "castanets", 86: "mute surdo", 87: "open surdo",
}
assert len(DRUM_KEYS) == 65
