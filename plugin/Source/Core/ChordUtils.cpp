#include "Core/ChordUtils.h"

#include <array>

namespace midimaster
{
namespace
{
const char* const kChordRoots[12] = { "C", "Cs", "D", "Ds", "E", "F", "Fs", "G", "Gs", "A", "As", "B" };
const char* const kChordQualities[6] = { "maj", "min", "7", "maj7", "min7", "sus" };

int baseLetterPitchClass (juce::juce_wchar letter)
{
    switch (juce::CharacterFunctions::toUpperCase (letter))
    {
        case 'C': return 0;
        case 'D': return 2;
        case 'E': return 4;
        case 'F': return 5;
        case 'G': return 7;
        case 'A': return 9;
        case 'B': return 11;
        default:  return -1;
    }
}

juce::String qualityToken (const juce::String& rawSuffix)
{
    auto suffix = rawSuffix.toLowerCase().removeCharacters (" \t()[]");
    suffix = suffix.replace ("\u266f", "#").replace ("\u266d", "b");

    if (suffix.isEmpty())
        return "maj";

    if (suffix.contains ("sus"))
        return "sus";

    if (suffix.contains ("maj7") || suffix.contains ("ma7") || suffix.contains ("m7+"))
        return "maj7";

    const bool minorish = suffix.startsWith ("m")
                          || suffix.startsWith ("-")
                          || suffix.contains ("min")
                          || suffix.contains ("dim")
                          || suffix.contains ("\u00b0")
                          || suffix.contains ("\u00f8");

    if (minorish)
        return suffix.contains ("7") || suffix.contains ("9") || suffix.contains ("11")
                   || suffix.contains ("13") ? "min7" : "min";

    if (suffix.contains ("dim") || suffix.contains ("\u00b0"))
        return "min";

    if (suffix.contains ("aug") || suffix.startsWith ("+"))
        return "maj";

    if (suffix == "7" || suffix.startsWith ("7") || suffix.startsWith ("9")
        || suffix.startsWith ("11") || suffix.startsWith ("13") || suffix.contains ("dom7"))
        return "7";

    return "maj";
}
} // namespace

juce::String normalizeChordSymbol (const juce::String& symbol)
{
    auto text = symbol.trim();
    if (text.isEmpty())
        return "CHORD_NONE";

    text = text.replace ("\u266f", "#").replace ("\u266d", "b");
    const auto upper = text.toUpperCase();
    if (upper == "N.C." || upper == "NC" || upper == "NONE" || upper == "N/A")
        return "CHORD_NONE";

    const auto letter = text[0];
    auto rootPc = baseLetterPitchClass (letter);
    if (rootPc < 0)
        return "CHORD_NONE";

    int cursor = 1;
    while (cursor < text.length())
    {
        const auto c = text[cursor];
        if (c == '#')
        {
            rootPc = (rootPc + 1) % 12;
            ++cursor;
        }
        else if (c == 'b')
        {
            rootPc = (rootPc + 11) % 12;
            ++cursor;
        }
        else
        {
            break;
        }
    }

    auto suffix = text.substring (cursor);
    // Slash chords keep the root harmony; the bass note only affects voicing/bias.
    const int slash = suffix.indexOfChar ('/');
    if (slash >= 0)
        suffix = suffix.substring (0, slash);

    const auto quality = qualityToken (suffix);
    return juce::String ("CHORD_") + kChordRoots[rootPc] + "_" + quality;
}

juce::String estimateChordToken (const int pitchClassCounts[12])
{
    double total = 0.0;
    for (int i = 0; i < 12; ++i)
        total += juce::jmax (0, pitchClassCounts[i]);

    if (total < 2.0)
        return "CHORD_NONE";

    static const int intervals[6][4] = {
        { 0, 4, 7, -1 }, { 0, 3, 7, -1 }, { 0, 4, 7, 10 },
        { 0, 4, 7, 11 }, { 0, 3, 7, 10 }, { 0, 5, 7, -1 }
    };

    juce::String best = "CHORD_NONE";
    double bestScore = 0.0;
    for (int root = 0; root < 12; ++root)
    {
        for (int quality = 0; quality < 6; ++quality)
        {
            double inChord = 0.0;
            int chordSize = 0;
            for (int note = 0; note < 4; ++note)
            {
                const int interval = intervals[quality][note];
                if (interval < 0)
                    continue;
                ++chordSize;
                inChord += juce::jmax (0, pitchClassCounts[(root + interval) % 12]);
            }

            const double score = inChord / total - 0.04 * chordSize;
            if (score > bestScore)
            {
                bestScore = score;
                best = juce::String ("CHORD_") + kChordRoots[root] + "_" + kChordQualities[quality];
            }
        }
    }

    return bestScore >= 0.45 ? best : "CHORD_NONE";
}

bool parseTimeSignature (const juce::String& text, int& numerator, int& denominator)
{
    auto raw = text.trim();
    if (raw.isEmpty())
        return false;

    const int separator = raw.indexOfAnyOf ("/_");
    if (separator <= 0)
        return false;

    const int num = raw.substring (0, separator).trim().getIntValue();
    const int den = raw.substring (separator + 1).trim().getIntValue();
    if (num <= 0 || den <= 0)
        return false;

    numerator = num;
    denominator = den;
    return true;
}

juce::String timeSignatureString (int numerator, int denominator)
{
    return juce::String (juce::jmax (1, numerator)) + "/" + juce::String (juce::jmax (1, denominator));
}
} // namespace midimaster
