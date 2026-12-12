#pragma once

#include <juce_core/juce_core.h>

namespace midimaster
{
/** Normalize a user chord symbol to one of the 73 canonical CHORD_* tokens. */
juce::String normalizeChordSymbol (const juce::String& symbol);

/** Estimate a CHORD_* token from a 12-bin pitch-class histogram. */
juce::String estimateChordToken (const int pitchClassCounts[12]);

/** Parse "4/4", "4_4", "7/8" etc. Returns false when the string is invalid. */
bool parseTimeSignature (const juce::String& text, int& numerator, int& denominator);

juce::String timeSignatureString (int numerator, int denominator);
} // namespace midimaster
