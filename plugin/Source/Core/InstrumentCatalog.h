#pragma once

#include <juce_core/juce_core.h>

namespace midimaster
{
inline constexpr int kNumInstruments = 140;
inline constexpr int kNumRoles = 7;
inline constexpr int kDrumInstrumentId = 128;
inline constexpr int kDrumChannel = 10;

const juce::StringArray& instrumentNames();
const juce::StringArray& trackRoleNames();
const juce::StringArray& ensemblePresetNames();

juce::String instrumentName (int instrumentId);
juce::String roleName (int roleId);
int roleIdFromName (const juce::String& name);
int defaultRoleForInstrument (int instrumentId);
int gmProgramForInstrument (int instrumentId);
bool isDrumInstrument (int instrumentId);
bool isValidInstrument (int instrumentId);
} // namespace midimaster
