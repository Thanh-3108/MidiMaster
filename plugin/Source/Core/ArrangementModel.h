#pragma once

#include <juce_audio_basics/juce_audio_basics.h>
#include <juce_core/juce_core.h>
#include <juce_data_structures/juce_data_structures.h>

#include <vector>

namespace midimaster
{
struct NoteEvent
{
    int startTicks = 0;
    int durTicks = 1;
    int pitch = 60;
    int velocity = 80;
};

struct PitchBendEvent
{
    int timeTicks = 0;
    int value = 0;
};

struct SustainEvent
{
    int timeTicks = 0;
    int value = 0;
};

struct TrackSlot
{
    int slotIdx = 0;
    juce::String label;
    int instId = 0;
    int roleId = 0;
    int channel = 1;
    juce::String state { "LOCK" };
    bool isDrum = false;
    std::vector<NoteEvent> notes;
    std::vector<PitchBendEvent> pitchBends;
    std::vector<SustainEvent> sustains;

    int noteCount() const noexcept { return static_cast<int> (notes.size()); }
    bool isMuted() const noexcept { return state == "MUTE"; }
};

class ArrangementModel
{
public:
    ArrangementModel();

    void resetToDefaults();

    // Presets / slots
    bool selectPreset (const juce::String& displayName, juce::String& error);
    void addSubtrackForRole (int roleId);
    int addSubtrackForRoleName (const juce::String& roleNameOrIndex);
    int addInstrumentSlot (int instrumentId);
    bool setSlotState (int slotIdx, const juce::String& state);
    bool setSlotInstrument (int slotIdx, int instrumentId);
    bool setSlotChannel (int slotIdx, int channel);
    TrackSlot* findSlot (int slotIdx);
    const TrackSlot* findSlot (int slotIdx) const;
    void reassignChannels();

    // Header/ruler/dock state
    void setMode (const juce::String& modeName);
    void setBars (int barsValue);
    void setDawSync (bool enabled);
    void applyHostTempo (double bpm, const juce::String& timeSig);
    void toggleAudition();
    void setChordsFromText (const juce::String& pipeSeparated);
    void detectChords (bool onlyLocked = false);
    void parseAndSetMaskSpan (const juce::String& text);
    void setMaskSpan (int barStart, int barEnd);
    void setCreativity (float value);
    void setDensity (const juce::String& label);
    void setExpressionDepth (float value);

    // MIDI import/export
    bool importMidiFile (const juce::File& file, juce::String& error);
    bool importMidiData (const void* data, int size, juce::String& error);
    bool exportMidiFile (const juce::File& file, bool activeOnly, juce::String& error);
    bool exportMidiData (juce::MemoryBlock& destination, bool activeOnly, juce::String& error);

    // Sidecar-facing helpers
    juce::var buildGeneratePayload (bool infill, int targetSlotIdx, const juce::String& presetId) const;
    juce::var buildVariantsPayload (const std::vector<int>& targetSlotIdxs, int nVariants) const;
    bool mergeGeneratedSlots (const juce::var& slots, juce::String& error, bool onlyTarget = false, int targetSlotIdx = -1);
    void setGenerationStats (double tokensPerSecond, int generatedNotes);

    // Read-only state
    const std::vector<TrackSlot>& getSlots() const noexcept { return slots; }
    std::vector<TrackSlot>& getSlots() noexcept { return slots; }
    const juce::StringArray& getRawChords() const noexcept { return rawChords; }
    const juce::StringArray& getNormalizedChords() const noexcept { return normalizedChords; }
    const juce::StringArray& getUserChords() const noexcept { return userChords; }
    int getTotalBars() const noexcept { return totalBars; }
    int getMaskStart() const noexcept { return maskStart; }
    int getMaskEnd() const noexcept { return maskEnd; }
    juce::String getTimeSignature() const;
    int getBarTicks() const;
    int countChannelCollisions() const;
    int totalNoteCount() const;
    bool hasAnyNotes() const;

    // UI projection
    juce::var toJson() const;
    juce::String presetId() const;

    // Plugin-state serialization
    juce::ValueTree toValueTree() const;
    bool fromValueTree (const juce::ValueTree& tree, juce::String& error);

    struct ArrangerGuidance
    {
        bool active = false;
        juce::String genre;
        juce::String rhythm;
        double lockedDensityRatio = 1.0;
        double leadBusyRatio = 0.0;
        double breathingBias = 0.0;
        double registerPenalty = 0.0;
        int avoidPitchLow = -1;
        int avoidPitchHigh = -1;
        double chordBias = 1.25;
    };

    // Plain fields shared with the editor/probe.
    ArrangerGuidance arrangerGuidance;
    juce::String presetName { "Image Ensemble 13-Track" };
    juce::String mode { "New Arrangement" };
    int totalBars = 8;
    bool dawSync = true;
    double hostBpm = 120.0;
    double manualBpm = 120.0;
    int timeSigNum = 4;
    int timeSigDen = 4;
    int ticksPerBeat = 480;
    bool auditionPlaying = false;
    bool fallbackSynthReady = true;
    bool sidecarConnected = false;
    juce::String sidecarBackend { "offline" };
    juce::String sidecarStatusText { "Sidecar offline" };
    juce::String sidecarUrl { "http://127.0.0.1:8765" };
    juce::String soundFontPath;
    juce::String soundFontName { "MidiMaster Preview" };
    bool soundFontReady = false;
    bool soundFontIsGm = false;
    float creativity = 0.55f;
    float noteDensity = 0.50f;
    float expressionDepth = 0.70f;
    juce::String densityLabel { "MED" };
    int maskStart = 0;
    int maskEnd = 7;
    int activeSlot = 0;
    juce::String instrumentFilter;
    bool expressionOverlaysVisible = false;
    bool importDropTarget = true;
    bool importedArrangement = false;
    juce::String lastError;
    juce::String lastWarning;
    double generateProgress = 0.0;
    double tokensPerSec = 0.0;
    int generatedNoteCount = 0;

private:
    std::vector<TrackSlot> slots;
    juce::StringArray rawChords;
    juce::StringArray normalizedChords;
    juce::StringArray userChords;

    void rebuildChordsForBars();
    void applyPresetEntries (const std::vector<TrackSlot>& entries);
    void setBarsInternal (int value, bool resetMask);
    int nextFreeChannel (int preferred, int ignoreSlotIdx = -1) const;
    static bool isValidState (const juce::String& state);
    static juce::String presetIdForName (const juce::String& displayName);
    void ensureChordLengths();
    juce::var slotToJson (const TrackSlot& slot) const;
};
} // namespace midimaster
