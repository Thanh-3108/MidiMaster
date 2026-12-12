#include "Core/InstrumentCatalog.h"

namespace midimaster
{
namespace
{
const char* const kInstrumentNames[kNumInstruments] = {
    "Acoustic Grand Piano", "Bright Acoustic Piano", "Electric Grand Piano", "Honky-tonk Piano",
    "Electric Piano 1", "Electric Piano 2", "Harpsichord", "Clavinet",
    "Celesta", "Glockenspiel", "Music Box", "Vibraphone",
    "Marimba", "Xylophone", "Tubular Bells", "Dulcimer",
    "Drawbar Organ", "Percussive Organ", "Rock Organ", "Church Organ",
    "Reed Organ", "Accordion", "Harmonica", "Tango Accordion",
    "Acoustic Guitar (Nylon)", "Acoustic Guitar (Steel)", "Electric Guitar (Jazz)",
    "Electric Guitar (Clean)", "Electric Guitar (Muted)", "Overdriven Guitar",
    "Distortion Guitar", "Guitar Harmonics", "Acoustic Bass", "Electric Bass (Finger)",
    "Electric Bass (Pick)", "Fretless Bass", "Slap Bass 1", "Slap Bass 2",
    "Synth Bass 1", "Synth Bass 2", "Violin", "Viola",
    "Cello", "Contrabass", "Tremolo Strings", "Pizzicato Strings",
    "Orchestral Harp", "Timpani", "String Ensemble 1", "String Ensemble 2",
    "Synth Strings 1", "Synth Strings 2", "Choir Aahs", "Voice Oohs",
    "Synth Voice", "Orchestra Hit", "Trumpet", "Trombone",
    "Tuba", "Muted Trumpet", "French Horn", "Brass Section",
    "Synth Brass 1", "Synth Brass 2", "Soprano Sax", "Alto Sax",
    "Tenor Sax", "Baritone Sax", "Oboe", "English Horn",
    "Bassoon", "Clarinet", "Piccolo", "Flute",
    "Recorder", "Pan Flute", "Blown Bottle", "Shakuhachi",
    "Whistle", "Ocarina", "Lead 1 (Square)", "Lead 2 (Sawtooth)",
    "Lead 3 (Calliope)", "Lead 4 (Chiff)", "Lead 5 (Charang)", "Lead 6 (Voice)",
    "Lead 7 (Fifths)", "Lead 8 (Bass + Lead)", "Pad 1 (New Age)", "Pad 2 (Warm)",
    "Pad 3 (Polysynth)", "Pad 4 (Choir)", "Pad 5 (Bowed)", "Pad 6 (Metallic)",
    "Pad 7 (Halo)", "Pad 8 (Sweep)", "FX 1 (Rain)", "FX 2 (Soundtrack)",
    "FX 3 (Crystal)", "FX 4 (Atmosphere)", "FX 5 (Brightness)", "FX 6 (Goblins)",
    "FX 7 (Echoes)", "FX 8 (Sci-Fi)", "Sitar", "Banjo",
    "Shamisen", "Koto", "Kalimba", "Bag pipe",
    "Fiddle", "Shanai", "Tinkle Bell", "Agogo",
    "Steel Drums", "Woodblock", "Taiko Drum", "Melodic Tom",
    "Synth Drum", "Reverse Cymbal", "Guitar Fret Noise", "Breath Noise",
    "Seashore", "Bird Tweet", "Telephone Ring", "Helicopter",
    "Applause", "Gunshot", "Drum Kit", "Erhu",
    "Guzheng", "Pipa", "Dizi", "Xiao",
    "Yangqin", "Violin 2", "New Age Synth Counter/Arp", "Zhonghu / Cello East",
    "Guqin", "Suona"
};

const char* const kRoleNames[kNumRoles] = {
    "MELODY_LEAD", "COUNTER_ARP", "HARMONY_PAD", "ACCOMPANIMENT",
    "ENSEMBLE_INNER", "BASS", "DRUMS"
};

juce::StringArray makeStringArray (const char* const* values, int count)
{
    juce::StringArray result;
    for (int i = 0; i < count; ++i)
        result.add (values[i]);
    return result;
}
} // namespace

const juce::StringArray& instrumentNames()
{
    static const juce::StringArray names = makeStringArray (kInstrumentNames, kNumInstruments);
    return names;
}

const juce::StringArray& trackRoleNames()
{
    static const juce::StringArray names = makeStringArray (kRoleNames, kNumRoles);
    return names;
}

const juce::StringArray& ensemblePresetNames()
{
    static const juce::StringArray names {
        "Image Ensemble 13-Track",
        "East-West Cinematic",
        "Chinese Folk Quintet",
        "Modern C-Pop Ballad"
    };
    return names;
}

juce::String instrumentName (int instrumentId)
{
    if (instrumentId >= 0 && instrumentId < kNumInstruments)
        return instrumentNames()[instrumentId];
    return "Acoustic Grand Piano";
}

juce::String roleName (int roleId)
{
    if (roleId >= 0 && roleId < kNumRoles)
        return trackRoleNames()[roleId];
    return trackRoleNames()[0];
}

int roleIdFromName (const juce::String& name)
{
    for (int i = 0; i < kNumRoles; ++i)
        if (trackRoleNames()[i].equalsIgnoreCase (name.trim()))
            return i;
    return -1;
}

int defaultRoleForInstrument (int instrumentId)
{
    if (instrumentId == kDrumInstrumentId)
        return roleIdFromName ("DRUMS");

    if (instrumentId >= 0 && instrumentId <= 7)   return roleIdFromName ("ACCOMPANIMENT");
    if (instrumentId <= 15)                        return roleIdFromName ("COUNTER_ARP");
    if (instrumentId <= 23)                        return roleIdFromName ("HARMONY_PAD");
    if (instrumentId <= 31)                        return roleIdFromName ("ACCOMPANIMENT");
    if (instrumentId <= 39)                        return roleIdFromName ("BASS");
    if (instrumentId <= 47)                        return roleIdFromName ("ENSEMBLE_INNER");
    if (instrumentId <= 55)                        return roleIdFromName ("HARMONY_PAD");
    if (instrumentId <= 79)                        return roleIdFromName ("MELODY_LEAD");
    if (instrumentId <= 103)                       return roleIdFromName ("HARMONY_PAD");
    if (instrumentId <= 111)                       return roleIdFromName ("MELODY_LEAD");
    if (instrumentId <= 119)                       return roleIdFromName ("COUNTER_ARP");
    if (instrumentId <= 127)                       return roleIdFromName ("HARMONY_PAD");

    switch (instrumentId)
    {
        case 129: return roleIdFromName ("MELODY_LEAD");
        case 130: return roleIdFromName ("ACCOMPANIMENT");
        case 131: return roleIdFromName ("COUNTER_ARP");
        case 132: return roleIdFromName ("MELODY_LEAD");
        case 133: return roleIdFromName ("MELODY_LEAD");
        case 134: return roleIdFromName ("ACCOMPANIMENT");
        case 135: return roleIdFromName ("ENSEMBLE_INNER");
        case 136: return roleIdFromName ("COUNTER_ARP");
        case 137: return roleIdFromName ("ENSEMBLE_INNER");
        case 138: return roleIdFromName ("ACCOMPANIMENT");
        case 139: return roleIdFromName ("MELODY_LEAD");
        default:  return roleIdFromName ("ACCOMPANIMENT");
    }
}

bool isDrumInstrument (int instrumentId)
{
    return instrumentId == kDrumInstrumentId;
}

int gmProgramForInstrument (int instrumentId)
{
    if (instrumentId < 0)
        return 0;
    if (instrumentId <= 127)
        return instrumentId;

    // Extended East-West instruments borrow the closest General MIDI program so a
    // bundled GM SoundFont still auditions the intended timbre.
    switch (instrumentId)
    {
        case 128: return 0;   // Drum Kit (drum channel)
        case 129: return 110; // Erhu -> Fiddle
        case 130: return 107; // Guzheng -> Koto
        case 131: return 106; // Pipa -> Shamisen
        case 132: return 75;  // Dizi -> Pan Flute
        case 133: return 77;  // Xiao -> Whistle (matches contract extended_to_gm_playback)
        case 134: return 15;  // Yangqin -> Dulcimer
        case 135: return 48;  // Violin 2 -> String Ensemble 1
        case 136: return 88;  // New Age Synth Counter/Arp -> Pad 1
        case 137: return 42;  // Zhonghu / Cello East -> Cello
        case 138: return 107; // Guqin -> Koto
        case 139: return 111; // Suona -> Shanai
        default:  return 0;
    }
}

bool isValidInstrument (int instrumentId)
{
    return instrumentId >= 0 && instrumentId < kNumInstruments;
}
} // namespace midimaster
