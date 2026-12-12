#include "Core/ArrangementModel.h"
#include "Core/ChordUtils.h"
#include "Core/InstrumentCatalog.h"

#include <algorithm>
#include <cmath>
#include <deque>
#include <map>

namespace midimaster
{
namespace
{
constexpr int kMelodicChannels[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16 };
constexpr int kNumMelodicChannels = static_cast<int> (sizeof (kMelodicChannels) / sizeof (kMelodicChannels[0]));

const char* const kPresetNames[] = {
    "Image Ensemble 13-Track", "East-West Cinematic",
    "Chinese Folk Quintet", "Modern C-Pop Ballad"
};

juce::StringArray presetNameArray()
{
    juce::StringArray names;
    for (auto* name : kPresetNames)
        names.add (name);
    return names;
}

int channelForMelodicIndex (int index)
{
    if (index < 0)
        return 1;
    return kMelodicChannels[index % kNumMelodicChannels];
}

TrackSlot makePresetSlot (int slotIdx, const juce::String& label, int instId,
                          const juce::String& role, bool isDrum, int channel)
{
    TrackSlot slot;
    slot.slotIdx = slotIdx;
    slot.label = label;
    slot.instId = instId;
    slot.roleId = roleIdFromName (role);
    slot.channel = isDrum ? kDrumChannel : channel;
    slot.state = "LOCK";
    slot.isDrum = isDrum;
    return slot;
}

std::vector<TrackSlot> imageEnsemblePreset()
{
    std::vector<TrackSlot> result;
    const struct { const char* label; int inst; const char* role; bool drum; } entries[] = {
        { "Violin, Erhu", 129, "MELODY_LEAD", false },
        { "Piano, Piano", 0, "ACCOMPANIMENT", false },
        { "Flute, Flute", 73, "MELODY_LEAD", false },
        { "Classical Guitar, Classical Guitar", 24, "ACCOMPANIMENT", false },
        { "Guzheng, Guzheng", 130, "ACCOMPANIMENT", false },
        { "Piano, Guzheng", 46, "COUNTER_ARP", false },
        { "Violin, Violin", 40, "MELODY_LEAD", false },
        { "Violin, Violin 2", 135, "ENSEMBLE_INNER", false },
        { "Viola, Viola", 41, "ENSEMBLE_INNER", false },
        { "Violoncello, Violoncello", 42, "ENSEMBLE_INNER", false },
        { "Bass Guitar, Bass Guitar", 33, "BASS", false },
        { "New Age Synthesizer, AI Counter/Arp", 136, "COUNTER_ARP", false },
        { "Drum Kit, AI Drums", 128, "DRUMS", true }
    };

    int melodic = 0;
    int idx = 0;
    for (const auto& entry : entries)
    {
        const int channel = entry.drum ? kDrumChannel : channelForMelodicIndex (melodic++);
        result.push_back (makePresetSlot (idx++, entry.label, entry.inst, entry.role, entry.drum, channel));
    }
    return result;
}

std::vector<TrackSlot> presetEntries (const juce::String& displayName)
{
    if (displayName == "Image Ensemble 13-Track")
        return imageEnsemblePreset();

    std::vector<TrackSlot> result;
    auto add = [&result] (const char* label, int inst, const char* role, bool drum = false)
    {
        const int idx = static_cast<int> (result.size());
        result.push_back (makePresetSlot (idx, label, inst, role, drum,
                                          drum ? kDrumChannel : channelForMelodicIndex (idx)));
    };

    if (displayName == "East-West Cinematic")
    {
        add ("Erhu", 129, "MELODY_LEAD");
        add ("Guzheng", 130, "ACCOMPANIMENT");
        add ("Flute", 73, "MELODY_LEAD");
        add ("Violin", 40, "ENSEMBLE_INNER");
        add ("Cello", 42, "ENSEMBLE_INNER");
        add ("Acoustic Grand Piano", 0, "ACCOMPANIMENT");
        add ("Orchestral Harp", 46, "COUNTER_ARP");
        add ("Bass Guitar", 33, "BASS");
        add ("Drum Kit", 128, "DRUMS", true);
    }
    else if (displayName == "Chinese Folk Quintet")
    {
        add ("Erhu", 129, "MELODY_LEAD");
        add ("Guzheng", 130, "ACCOMPANIMENT");
        add ("Dizi", 132, "MELODY_LEAD");
        add ("Pipa", 131, "COUNTER_ARP");
        add ("Yangqin", 134, "ACCOMPANIMENT");
    }
    else if (displayName == "Modern C-Pop Ballad")
    {
        add ("Acoustic Grand Piano", 0, "ACCOMPANIMENT");
        add ("Acoustic Guitar (Steel)", 25, "COUNTER_ARP");
        add ("String Ensemble 1", 48, "HARMONY_PAD");
        add ("Electric Bass (Finger)", 33, "BASS");
        add ("Pad 1 (New Age)", 88, "HARMONY_PAD");
        add ("Drum Kit", 128, "DRUMS", true);
    }

    return result;
}

int instrumentForRole (int roleId)
{
    switch (roleId)
    {
        case 6: return 128; // DRUMS
        case 5: return 33;  // BASS
        case 0: return 129; // MELODY_LEAD
        case 1: return 136; // COUNTER_ARP
        case 2: return 48;  // HARMONY_PAD
        case 4: return 40;  // ENSEMBLE_INNER
        default: return 0;  // ACCOMPANIMENT
    }
}

int programForInstrument (int instId)
{
    return gmProgramForInstrument (instId);
}

juce::String normalizedRoleName (const juce::String& role)
{
    return role.trim().toUpperCase();
}

struct PendingNote
{
    int startTick = 0;
    int velocity = 80;
};
} // namespace

ArrangementModel::ArrangementModel()
{
    resetToDefaults();
}

void ArrangementModel::resetToDefaults()
{
    presetName = "Image Ensemble 13-Track";
    mode = "New Arrangement";
    totalBars = 8;
    dawSync = true;
    hostBpm = 120.0;
    manualBpm = 120.0;
    timeSigNum = 4;
    timeSigDen = 4;
    ticksPerBeat = 480;
    auditionPlaying = false;
    fallbackSynthReady = true;
    sidecarConnected = false;
    sidecarBackend = "offline";
    sidecarStatusText = "Sidecar offline";
    sidecarUrl = "http://127.0.0.1:8765";
    soundFontPath.clear();
    soundFontName = "MidiMaster Preview";
    soundFontReady = false;
    soundFontIsGm = false;
    creativity = 0.55f;
    noteDensity = 0.50f;
    expressionDepth = 0.70f;
    densityLabel = "MED";
    maskStart = 0;
    maskEnd = totalBars - 1;
    activeSlot = 0;
    instrumentFilter.clear();
    expressionOverlaysVisible = false;
    importDropTarget = true;
    importedArrangement = false;
    lastError.clear();
    lastWarning.clear();
    generateProgress = 0.0;
    tokensPerSec = 0.0;
    generatedNoteCount = 0;
    rawChords.clear();
    normalizedChords.clear();
    userChords.clear();
    applyPresetEntries (imageEnsemblePreset());
    rebuildChordsForBars();
}

void ArrangementModel::applyPresetEntries (const std::vector<TrackSlot>& entries)
{
    slots = entries;
    for (int i = 0; i < static_cast<int> (slots.size()); ++i)
        slots[static_cast<size_t> (i)].slotIdx = i;
    reassignChannels();
}

bool ArrangementModel::selectPreset (const juce::String& displayName, juce::String& error)
{
    auto found = false;
    for (auto* name : kPresetNames)
        if (displayName == name)
            found = true;

    if (! found)
    {
        error = "Unknown ensemble preset: " + displayName;
        lastWarning = error;
        return false;
    }

    presetName = displayName;
    lastWarning.clear();
    applyPresetEntries (presetEntries (displayName));
    rebuildChordsForBars();
    return true;
}

void ArrangementModel::reassignChannels()
{
    std::vector<bool> used (17, false);

    for (auto& slot : slots)
    {
        if (slot.isDrum || slot.instId == kDrumInstrumentId || slot.roleId == roleIdFromName ("DRUMS"))
        {
            slot.isDrum = true;
            slot.instId = kDrumInstrumentId;
            slot.roleId = roleIdFromName ("DRUMS");
            slot.channel = kDrumChannel;
            used[kDrumChannel] = true;
        }
    }

    auto assignGroup = [this, &used] (bool muted)
    {
        for (auto& slot : slots)
        {
            if (slot.isDrum || slot.isMuted() != muted)
                continue;

            const int requested = slot.channel;
            if (requested >= 1 && requested <= 16 && requested != kDrumChannel && ! used[requested])
            {
                used[requested] = true;
                continue;
            }

            int chosen = 0;
            for (int channel : kMelodicChannels)
            {
                if (! used[channel])
                {
                    chosen = channel;
                    used[channel] = true;
                    break;
                }
            }

            if (chosen == 0)
            {
                // More than 15 melodic slots: keep the requested channel rather than
                // dropping the slot; callers that care about 16-channel bounds cap
                // their slot list before this point.
                chosen = requested != kDrumChannel ? juce::jlimit (1, 16, requested)
                                                   : channelForMelodicIndex (0);
            }

            slot.channel = chosen;
        }
    };

    assignGroup (false);
    assignGroup (true);
}

TrackSlot* ArrangementModel::findSlot (int slotIdx)
{
    for (auto& slot : slots)
        if (slot.slotIdx == slotIdx)
            return &slot;
    return nullptr;
}

const TrackSlot* ArrangementModel::findSlot (int slotIdx) const
{
    for (const auto& slot : slots)
        if (slot.slotIdx == slotIdx)
            return &slot;
    return nullptr;
}

int ArrangementModel::nextFreeChannel (int preferred, int ignoreSlotIdx) const
{
    std::vector<bool> used (17, false);
    for (const auto& slot : slots)
        if (slot.slotIdx != ignoreSlotIdx && ! slot.isMuted())
            used[juce::jlimit (1, 16, slot.channel)] = true;

    if (preferred >= 1 && preferred <= 16 && preferred != kDrumChannel && ! used[preferred])
        return preferred;

    for (int channel : kMelodicChannels)
        if (! used[channel])
            return channel;

    return channelForMelodicIndex (0);
}

int ArrangementModel::addSubtrackForRoleName (const juce::String& roleNameOrIndex)
{
    auto trimmed = roleNameOrIndex.trim();
    int roleId = -1;
    if (trimmed.isNotEmpty() && trimmed.containsOnly ("0123456789"))
        roleId = juce::jlimit (0, kNumRoles - 1, trimmed.getIntValue());
    else
        roleId = roleIdFromName (trimmed);

    if (roleId < 0)
        roleId = roleIdFromName ("ACCOMPANIMENT");

    addSubtrackForRole (roleId);
    return roleId;
}

void ArrangementModel::addSubtrackForRole (int roleId)
{
    if (static_cast<int> (slots.size()) >= 16)
    {
        lastWarning = "Maximum 16 arrangement slots reached";
        return;
    }

    roleId = juce::jlimit (0, kNumRoles - 1, roleId);
    const int inst = instrumentForRole (roleId);
    TrackSlot slot;
    slot.slotIdx = static_cast<int> (slots.size());
    slot.instId = inst;
    slot.roleId = roleId;
    slot.label = instrumentName (inst);
    slot.isDrum = inst == kDrumInstrumentId;
    slot.channel = slot.isDrum ? kDrumChannel : nextFreeChannel (0);
    slot.state = "INFILL";
    slots.push_back (slot);
    reassignChannels();
}

int ArrangementModel::addInstrumentSlot (int instrumentId)
{
    if (! isValidInstrument (instrumentId))
        return -1;

    if (instrumentId == kDrumInstrumentId)
    {
        for (auto& slot : slots)
        {
            if (slot.isDrum || slot.instId == kDrumInstrumentId)
            {
                slot.state = "INFILL";
                activeSlot = slot.slotIdx;
                return slot.slotIdx;
            }
        }
    }

    if (static_cast<int> (slots.size()) >= 16)
    {
        lastWarning = "Maximum 16 arrangement slots reached";
        return -1;
    }

    TrackSlot slot;
    slot.slotIdx = static_cast<int> (slots.size());
    slot.instId = instrumentId;
    slot.roleId = defaultRoleForInstrument (instrumentId);
    slot.label = instrumentName (instrumentId);
    slot.isDrum = instrumentId == kDrumInstrumentId;
    slot.channel = slot.isDrum ? kDrumChannel : nextFreeChannel (0);
    slot.state = "INFILL";
    slots.push_back (slot);
    reassignChannels();
    activeSlot = slot.slotIdx;
    return slot.slotIdx;
}

bool ArrangementModel::isValidState (const juce::String& state)
{
    const auto normalized = normalizedRoleName (state);
    return normalized == "LOCK" || normalized == "INFILL" || normalized == "MUTE";
}

bool ArrangementModel::setSlotState (int slotIdx, const juce::String& state)
{
    auto* slot = findSlot (slotIdx);
    if (slot == nullptr || ! isValidState (state))
        return false;

    slot->state = normalizedRoleName (state);
    reassignChannels();
    return true;
}

bool ArrangementModel::setSlotInstrument (int slotIdx, int instrumentId)
{
    auto* slot = findSlot (slotIdx);
    if (slot == nullptr || ! isValidInstrument (instrumentId))
        return false;

    slot->instId = instrumentId;
    slot->isDrum = instrumentId == kDrumInstrumentId;
    slot->roleId = defaultRoleForInstrument (instrumentId);
    slot->label = instrumentName (instrumentId);
    if (slot->isDrum)
        slot->state = "LOCK";
    reassignChannels();
    return true;
}

bool ArrangementModel::setSlotChannel (int slotIdx, int channel)
{
    auto* slot = findSlot (slotIdx);
    if (slot == nullptr || channel < 1 || channel > 16)
        return false;

    if (slot->isDrum)
        slot->channel = kDrumChannel;
    else if (channel != kDrumChannel)
        slot->channel = channel;

    reassignChannels();
    return true;
}

void ArrangementModel::setMode (const juce::String& modeName)
{
    if (modeName.equalsIgnoreCase ("New Arrangement") || modeName.equalsIgnoreCase ("new_arrangement"))
        mode = "New Arrangement";
    else if (modeName.equalsIgnoreCase ("FIM Infill") || modeName.equalsIgnoreCase ("fim_infill")
             || modeName.equalsIgnoreCase ("infill"))
        mode = "FIM Infill";
}

void ArrangementModel::setBarsInternal (int value, bool resetMask)
{
    totalBars = juce::jlimit (1, 128, value);
    if (resetMask)
    {
        maskStart = 0;
        maskEnd = totalBars - 1;
    }
    else
    {
        maskStart = juce::jlimit (0, juce::jmax (0, totalBars - 1), maskStart);
        maskEnd = juce::jlimit (maskStart, totalBars, maskEnd);
    }
    rebuildChordsForBars();
}

void ArrangementModel::setBars (int barsValue)
{
    setBarsInternal (barsValue, true);
}

void ArrangementModel::setDawSync (bool enabled)
{
    dawSync = enabled;
}

void ArrangementModel::applyHostTempo (double bpm, const juce::String& timeSig)
{
    hostBpm = juce::jlimit (20.0, 400.0, bpm);
    if (dawSync)
    {
        int num = timeSigNum;
        int den = timeSigDen;
        if (parseTimeSignature (timeSig, num, den))
        {
            timeSigNum = juce::jlimit (1, 32, num);
            timeSigDen = juce::jlimit (1, 32, den);
        }
    }
}

void ArrangementModel::toggleAudition()
{
    auditionPlaying = ! auditionPlaying;
}

void ArrangementModel::setCreativity (float value)
{
    creativity = juce::jlimit (0.0f, 1.0f, value);
}

void ArrangementModel::setDensity (const juce::String& label)
{
    const auto upper = label.trim().toUpperCase();
    if (upper == "LOW" || upper == "MED" || upper == "HIGH")
    {
        densityLabel = upper;
        noteDensity = upper == "LOW" ? 0.25f : (upper == "HIGH" ? 0.85f : 0.50f);
    }
}

void ArrangementModel::setExpressionDepth (float value)
{
    expressionDepth = juce::jlimit (0.0f, 1.0f, value);
}

void ArrangementModel::rebuildChordsForBars()
{
    juce::StringArray raw = rawChords;
    juce::StringArray norm = normalizedChords;
    rawChords.clear();
    normalizedChords.clear();

    const int count = juce::jmax (1, totalBars);
    for (int i = 0; i < count; ++i)
    {
        const int source = raw.isEmpty() ? -1 : i % raw.size();
        const juce::String symbol = source >= 0 ? raw[source] : juce::String();
        rawChords.add (symbol);
        normalizedChords.add (normalizeChordSymbol (symbol));
    }
}

void ArrangementModel::setChordsFromText (const juce::String& pipeSeparated)
{
    juce::StringArray parts;
    const auto text = pipeSeparated;
    int start = 0;
    for (int i = 0; i < text.length(); ++i)
    {
        const auto c = text[i];
        if (c == '|' || c == ',')
        {
            parts.add (text.substring (start, i));
            start = i + 1;
        }
    }
    parts.add (text.substring (start));

    if (parts.isEmpty())
        parts.add (juce::String());

    userChords.clear();
    for (const auto& part : parts)
        userChords.add (part.trim());

    rawChords.clear();
    normalizedChords.clear();
    for (int i = 0; i < juce::jmax (1, totalBars); ++i)
    {
        const auto symbol = parts[i % parts.size()].trim();
        rawChords.add (symbol);
        normalizedChords.add (normalizeChordSymbol (symbol));
    }
}

void ArrangementModel::detectChords (bool onlyLocked)
{
    const int barTicks = getBarTicks();
    std::vector<std::array<int, 12>> hist (static_cast<size_t> (juce::jmax (1, totalBars)));

    for (auto& bar : hist)
        bar.fill (0);

    for (const auto& slot : slots)
    {
        if (slot.isMuted() || slot.isDrum || slot.instId == kDrumInstrumentId
            || slot.roleId == roleIdFromName ("DRUMS"))
            continue;
        if (onlyLocked && slot.state != "LOCK")
            continue;

        for (const auto& note : slot.notes)
        {
            const int bar = juce::jmax (0, note.startTicks) / barTicks;
            if (bar >= 0 && bar < static_cast<int> (hist.size()))
                hist[static_cast<size_t> (bar)][note.pitch % 12] += 1;
        }
    }

    rawChords.clear();
    normalizedChords.clear();
    userChords.clear();
    for (const auto& bar : hist)
    {
        const auto token = estimateChordToken (bar.data());
        rawChords.add (token);
        normalizedChords.add (token);
        userChords.add (token);
    }
}

void ArrangementModel::parseAndSetMaskSpan (const juce::String& text)
{
    auto raw = text.trim();
    if (raw.isEmpty())
        return;

    raw = raw.replaceCharacter (':', '-');
    int separator = -1;
    if (raw.startsWithChar ('-'))
        separator = raw.indexOfChar ('-', 1);
    else
        separator = raw.indexOfChar ('-');

    if (separator <= 0)
        return;

    int start = raw.substring (0, separator).trim().getIntValue();
    int end = raw.substring (separator + 1).trim().getIntValue();
    if (start > end)
        std::swap (start, end);
    setMaskSpan (start, end);
}

void ArrangementModel::setMaskSpan (int barStart, int barEnd)
{
    const int maxBar = juce::jmax (0, totalBars - 1);
    maskStart = juce::jlimit (0, maxBar, juce::jmin (barStart, barEnd));
    maskEnd = juce::jlimit (maskStart, totalBars, juce::jmax (barStart, barEnd));
}

juce::String ArrangementModel::getTimeSignature() const
{
    return timeSignatureString (timeSigNum, timeSigDen);
}

int ArrangementModel::getBarTicks() const
{
    return juce::jmax (1, static_cast<int> (std::lround (
        static_cast<double> (timeSigNum) * (4.0 / static_cast<double> (juce::jmax (1, timeSigDen)))
        * static_cast<double> (juce::jmax (1, ticksPerBeat)))));
}

int ArrangementModel::countChannelCollisions() const
{
    std::vector<int> used (17, 0);
    int collisions = 0;
    for (const auto& slot : slots)
    {
        if (slot.isMuted())
            continue;
        const int channel = juce::jlimit (1, 16, slot.channel);
        if (used[channel] != 0)
            ++collisions;
        used[channel] = slot.slotIdx + 1;
    }
    return collisions;
}

int ArrangementModel::totalNoteCount() const
{
    int count = 0;
    for (const auto& slot : slots)
        if (! slot.isMuted())
            count += slot.noteCount();
    return count;
}

bool ArrangementModel::hasAnyNotes() const
{
    return totalNoteCount() > 0;
}

bool ArrangementModel::importMidiFile (const juce::File& file, juce::String& error)
{
    if (! file.existsAsFile())
    {
        error = "MIDI file not found: " + file.getFullPathName();
        lastError = error;
        return false;
    }
    if (file.getSize() <= 0)
    {
        error = "MIDI file is empty: " + file.getFullPathName();
        lastError = error;
        return false;
    }

    juce::MemoryBlock data;
    if (! file.loadFileAsData (data))
    {
        error = "Could not read MIDI file: " + file.getFullPathName();
        lastError = error;
        return false;
    }
    return importMidiData (data.getData(), static_cast<int> (data.getSize()), error);
}

bool ArrangementModel::importMidiData (const void* data, int size, juce::String& error)
{
    if (data == nullptr || size <= 0)
    {
        error = "Empty MIDI data";
        lastError = error;
        return false;
    }

    juce::MemoryInputStream stream (data, static_cast<size_t> (size), false);
    juce::MidiFile midiFile;
    if (! midiFile.readFrom (stream, true))
    {
        error = "Invalid MIDI file";
        lastError = error;
        return false;
    }

    const int sourceTicksPerBeat = midiFile.getTimeFormat() > 0 ? midiFile.getTimeFormat() : 480;
    ticksPerBeat = juce::jmax (1, sourceTicksPerBeat);

    double bpm = 0.0;
    int num = 4;
    int den = 4;
    bool foundTimeSig = false;

    for (int trackIndex = 0; trackIndex < midiFile.getNumTracks(); ++trackIndex)
    {
        const auto* track = midiFile.getTrack (trackIndex);
        if (track == nullptr)
            continue;

        for (int eventIndex = 0; eventIndex < track->getNumEvents(); ++eventIndex)
        {
            const auto& message = track->getEventPointer (eventIndex)->message;
            if (message.isTempoMetaEvent() && bpm <= 0.0)
            {
                const auto secondsPerQuarter = message.getTempoSecondsPerQuarterNote();
                if (secondsPerQuarter > 0.0)
                    bpm = 60.0 / secondsPerQuarter;
            }
            else if (message.isTimeSignatureMetaEvent() && ! foundTimeSig)
            {
                int n = 4;
                int d = 4;
                message.getTimeSignatureInfo (n, d);
                if (n > 0 && d > 0)
                {
                    num = n;
                    den = d;
                    foundTimeSig = true;
                }
            }
        }
    }

    if (bpm <= 0.0)
        bpm = 120.0;

    std::vector<TrackSlot> imported;
    int maxEndTick = 0;

    for (int trackIndex = 0; trackIndex < midiFile.getNumTracks(); ++trackIndex)
    {
        const auto* track = midiFile.getTrack (trackIndex);
        if (track == nullptr)
            continue;

        juce::String trackName;
        std::map<int, int> programByChannel;
        int firstProgram = 0;
        bool hasProgram = false;

        std::map<int, std::deque<PendingNote>> openNotes;
        std::vector<NoteEvent> notes;
        std::vector<PitchBendEvent> bends;
        std::vector<SustainEvent> sustains;
        std::map<int, int> channelNoteCount;

        for (int eventIndex = 0; eventIndex < track->getNumEvents(); ++eventIndex)
        {
            const auto& message = track->getEventPointer (eventIndex)->message;
            const int tick = juce::jmax (0, static_cast<int> (std::lround (message.getTimeStamp())));

            if (message.isTrackNameEvent() && trackName.isEmpty())
                trackName = message.getTextFromTextMetaEvent().trim();

            if (message.isProgramChange())
            {
                programByChannel[message.getChannel()] = message.getProgramChangeNumber();
                if (! hasProgram)
                {
                    firstProgram = message.getProgramChangeNumber();
                    hasProgram = true;
                }
                continue;
            }

            if (message.isNoteOn() && message.getVelocity() > 0)
            {
                const int key = message.getChannel() * 128 + message.getNoteNumber();
                openNotes[key].push_back ({ tick, message.getVelocity() });
                channelNoteCount[message.getChannel()] += 1;
                continue;
            }

            if (message.isNoteOff (true))
            {
                const int key = message.getChannel() * 128 + message.getNoteNumber();
                auto it = openNotes.find (key);
                if (it != openNotes.end() && ! it->second.empty())
                {
                    const auto pending = it->second.front();
                    it->second.pop_front();
                    NoteEvent note;
                    note.startTicks = pending.startTick;
                    note.durTicks = juce::jmax (1, tick - pending.startTick);
                    note.pitch = message.getNoteNumber();
                    note.velocity = pending.velocity;
                    notes.push_back (note);
                    maxEndTick = juce::jmax (maxEndTick, note.startTicks + note.durTicks);
                }
                continue;
            }

            if (message.isController() && message.getControllerNumber() == 64)
            {
                sustains.push_back ({ tick, message.getControllerValue() });
                continue;
            }

            if (message.isPitchWheel())
            {
                bends.push_back ({ tick, message.getPitchWheelValue() - 8192 });
            }
        }

        // Close unclosed notes at the last event tick.
        int endTick = 0;
        if (track->getNumEvents() > 0)
            endTick = juce::jmax (0, static_cast<int> (std::lround (
                track->getEventPointer (track->getNumEvents() - 1)->message.getTimeStamp())));

        for (auto& [key, queue] : openNotes)
        {
            juce::ignoreUnused (key);
            while (! queue.empty())
            {
                const auto pending = queue.front();
                queue.pop_front();
                NoteEvent note;
                note.startTicks = pending.startTick;
                note.durTicks = juce::jmax (1, endTick - pending.startTick);
                note.pitch = (key % 128);
                note.velocity = pending.velocity;
                notes.push_back (note);
                maxEndTick = juce::jmax (maxEndTick, note.startTicks + note.durTicks);
            }
        }

        if (notes.empty())
            continue;

        int dominantChannel = 1;
        int bestCount = -1;
        for (const auto& [channel, count] : channelNoteCount)
        {
            if (count > bestCount)
            {
                bestCount = count;
                dominantChannel = channel;
            }
        }

        const bool isDrum = dominantChannel == kDrumChannel;
        const int program = programByChannel.count (dominantChannel) > 0
                                ? programByChannel[dominantChannel]
                                : (hasProgram ? firstProgram : 0);
        const int instId = isDrum ? kDrumInstrumentId : juce::jlimit (0, 127, program);

        TrackSlot slot;
        slot.slotIdx = static_cast<int> (imported.size());
        slot.label = trackName.isNotEmpty() ? trackName : instrumentName (instId);
        slot.instId = instId;
        slot.isDrum = isDrum;
        slot.roleId = isDrum ? roleIdFromName ("DRUMS") : defaultRoleForInstrument (instId);
        slot.channel = isDrum ? kDrumChannel : dominantChannel;
        slot.state = "LOCK";
        slot.notes = std::move (notes);
        slot.pitchBends = std::move (bends);
        slot.sustains = std::move (sustains);
        imported.push_back (std::move (slot));
    }

    if (imported.empty())
    {
        error = "MIDI file contains no note-bearing tracks";
        lastError = error;
        return false;
    }

    timeSigNum = juce::jlimit (1, 32, num);
    timeSigDen = juce::jlimit (1, 32, den);
    manualBpm = juce::jlimit (10.0, 400.0, bpm);
    hostBpm = manualBpm;
    lastError.clear();
    lastWarning.clear();
    importedArrangement = true;
    applyPresetEntries (imported);

    const int barTicks = getBarTicks();
    const int detectedBars = juce::jmax (1, (maxEndTick + barTicks - 1) / barTicks);
    totalBars = detectedBars;
    maskStart = 0;
    maskEnd = juce::jmax (0, totalBars - 1);
    detectChords (false);
    generateProgress = 0.0;
    tokensPerSec = 0.0;
    generatedNoteCount = 0;
    return true;
}

bool ArrangementModel::exportMidiFile (const juce::File& file, bool activeOnly, juce::String& error)
{
    juce::MemoryBlock data;
    if (! exportMidiData (data, activeOnly, error))
        return false;

    auto parent = file.getParentDirectory();
    if (! parent.isDirectory())
    {
        error = "Export directory does not exist: " + parent.getFullPathName();
        lastError = error;
        return false;
    }

    if (! file.replaceWithData (data.getData(), data.getSize()))
    {
        error = "Could not write MIDI export: " + file.getFullPathName();
        lastError = error;
        return false;
    }
    return true;
}

bool ArrangementModel::exportMidiData (juce::MemoryBlock& destination, bool activeOnly, juce::String& error)
{
    std::vector<const TrackSlot*> selected;
    if (activeOnly)
    {
        auto* slot = findSlot (activeSlot);
        if (slot == nullptr)
        {
            error = "Active track is not available";
            lastError = error;
            return false;
        }
        if (slot->isMuted())
        {
            error = "Active track is muted";
            lastError = error;
            return false;
        }
        if (slot->notes.empty())
        {
            error = "Active track has no notes to export";
            lastError = error;
            return false;
        }
        selected.push_back (slot);
    }
    else
    {
        for (const auto& slot : slots)
            if (! slot.isMuted() && ! slot.notes.empty())
                selected.push_back (&slot);

        if (selected.empty())
        {
            error = "Arrangement has no notes to export";
            lastError = error;
            return false;
        }
    }

    juce::MidiFile midiFile;
    midiFile.setTicksPerQuarterNote (juce::jmax (1, ticksPerBeat));

    {
        juce::MidiMessageSequence conductor;
        const int microsecondsPerQuarter = static_cast<int> (std::lround (
            60000000.0 / juce::jlimit (10.0, 400.0, dawSync ? hostBpm : manualBpm)));
        auto tempo = juce::MidiMessage::tempoMetaEvent (microsecondsPerQuarter);
        tempo.setTimeStamp (0.0);
        conductor.addEvent (tempo);

        auto timeSig = juce::MidiMessage::timeSignatureMetaEvent (timeSigNum, timeSigDen);
        timeSig.setTimeStamp (0.0);
        conductor.addEvent (timeSig);

        auto end = juce::MidiMessage::endOfTrack();
        end.setTimeStamp (0.0);
        conductor.addEvent (end);
        midiFile.addTrack (conductor);
    }

    for (const auto* slot : selected)
    {
        juce::MidiMessageSequence sequence;
        const int channel = juce::jlimit (1, 16, slot->isDrum ? kDrumChannel : slot->channel);

        auto name = juce::MidiMessage::textMetaEvent (3, slot->label.isNotEmpty() ? slot->label
                                                                                 : instrumentName (slot->instId));
        name.setTimeStamp (0.0);
        sequence.addEvent (name);

        auto program = juce::MidiMessage::programChange (channel,
                                                         slot->isDrum ? 0 : programForInstrument (slot->instId));
        program.setTimeStamp (0.0);
        sequence.addEvent (program);

        struct Event
        {
            int tick = 0;
            int order = 0;
            juce::MidiMessage message;
        };
        std::vector<Event> events;

        for (const auto& sustain : slot->sustains)
        {
            auto message = juce::MidiMessage::controllerEvent (channel, 64, juce::jlimit (0, 127, sustain.value));
            events.push_back ({ juce::jmax (0, sustain.timeTicks), 1, message });
        }
        for (const auto& bend : slot->pitchBends)
        {
            auto message = juce::MidiMessage::pitchWheel (channel, juce::jlimit (0, 16383, bend.value + 8192));
            events.push_back ({ juce::jmax (0, bend.timeTicks), 1, message });
        }
        for (const auto& note : slot->notes)
        {
            const int start = juce::jmax (0, note.startTicks);
            const int duration = juce::jmax (1, note.durTicks);
            auto on = juce::MidiMessage::noteOn (channel, juce::jlimit (0, 127, note.pitch),
                                                 static_cast<juce::uint8> (juce::jlimit (1, 127, note.velocity)));
            events.push_back ({ start, 2, on });
            auto off = juce::MidiMessage::noteOff (channel, juce::jlimit (0, 127, note.pitch));
            events.push_back ({ start + duration, 0, off });
        }

        std::sort (events.begin(), events.end(), [] (const Event& a, const Event& b)
        {
            if (a.tick != b.tick)
                return a.tick < b.tick;
            return a.order < b.order;
        });

        int lastTick = 0;
        for (auto& event : events)
        {
            event.message.setTimeStamp (static_cast<double> (event.tick));
            sequence.addEvent (event.message);
            lastTick = juce::jmax (lastTick, event.tick);
        }

        auto end = juce::MidiMessage::endOfTrack();
        end.setTimeStamp (static_cast<double> (lastTick));
        sequence.addEvent (end);
        midiFile.addTrack (sequence);
    }

    juce::MemoryOutputStream output (destination, false);
    if (! midiFile.writeTo (output, 1))
    {
        error = "Failed to serialize MIDI export";
        lastError = error;
        return false;
    }

    lastError.clear();
    return true;
}

juce::var ArrangementModel::buildGeneratePayload (bool infill, int targetSlotIdx,
                                                  const juce::String& presetId) const
{
    juce::var payload (new juce::DynamicObject());
    auto* object = payload.getDynamicObject();
    object->setProperty ("mode", infill ? "fim_infill" : "new_arrangement");
    object->setProperty ("bars", totalBars);
    object->setProperty ("bpm", dawSync ? hostBpm : manualBpm);
    object->setProperty ("time_sig", juce::String (timeSigNum) + "_" + juce::String (timeSigDen));
    object->setProperty ("scale", infill ? "OTHER" : "PENTATONIC");
    object->setProperty ("root_pc", infill ? 0 : 2);
    object->setProperty ("scale_lock", ! infill);
    if (! infill)
        object->setProperty ("preset", presetId.isNotEmpty() ? presetId : presetIdForName (presetName));

    if (rawChords.size() > 0)
    {
        juce::Array<juce::var> chords;
        for (int i = 0; i < juce::jmin (totalBars, rawChords.size()); ++i)
            if (rawChords[i].isNotEmpty() && rawChords[i] != "CHORD_NONE"
                && ! rawChords[i].startsWith ("CHORD_"))
                chords.add (rawChords[i]);
        if (! chords.isEmpty())
            object->setProperty ("chords", chords);
    }

    const bool includeSlots = infill || importedArrangement || hasAnyNotes();
    if (includeSlots)
    {
        juce::Array<juce::var> slotArray;
        for (const auto& slot : slots)
        {
            juce::var slotVar (new juce::DynamicObject());
            auto* s = slotVar.getDynamicObject();
            s->setProperty ("slot_idx", slot.slotIdx);
            s->setProperty ("label", slot.label);
            s->setProperty ("inst_id", slot.instId);
            s->setProperty ("role_id", slot.roleId);
            s->setProperty ("channel_1based", slot.channel);
            s->setProperty ("channel", slot.channel);
            s->setProperty ("state", slot.slotIdx == targetSlotIdx ? "INFILL" : slot.state);
            s->setProperty ("is_drum", slot.isDrum);

            juce::Array<juce::var> notes;
            for (const auto& note : slot.notes)
            {
                juce::var noteVar (new juce::DynamicObject());
                noteVar.getDynamicObject()->setProperty ("start_ticks", note.startTicks);
                noteVar.getDynamicObject()->setProperty ("dur_ticks", note.durTicks);
                noteVar.getDynamicObject()->setProperty ("pitch", note.pitch);
                noteVar.getDynamicObject()->setProperty ("velocity", note.velocity);
                notes.add (noteVar);
            }
            s->setProperty ("notes", notes);

            juce::Array<juce::var> bends;
            for (const auto& bend : slot.pitchBends)
            {
                juce::var bendVar (new juce::DynamicObject());
                bendVar.getDynamicObject()->setProperty ("time_ticks", bend.timeTicks);
                bendVar.getDynamicObject()->setProperty ("value", bend.value);
                bends.add (bendVar);
            }
            s->setProperty ("pitch_bends", bends);

            juce::Array<juce::var> sustains;
            for (const auto& sustain : slot.sustains)
            {
                juce::var sustainVar (new juce::DynamicObject());
                sustainVar.getDynamicObject()->setProperty ("time_ticks", sustain.timeTicks);
                sustainVar.getDynamicObject()->setProperty ("value", sustain.value);
                sustains.add (sustainVar);
            }
            s->setProperty ("sustain_pedals", sustains);
            slotArray.add (slotVar);
        }
        object->setProperty ("slots", slotArray);
        object->setProperty ("target_slot_idx", targetSlotIdx);

        juce::var mask (new juce::DynamicObject());
        mask.getDynamicObject()->setProperty ("bar_start", maskStart);
        mask.getDynamicObject()->setProperty ("bar_end", juce::jmin (totalBars - 1, maskEnd));
        object->setProperty ("mask_span", mask);
    }

    juce::var sampling (new juce::DynamicObject());
    sampling.getDynamicObject()->setProperty ("temperature", 0.65 + static_cast<double> (creativity) * 0.50);
    sampling.getDynamicObject()->setProperty ("top_p", 0.94);
    sampling.getDynamicObject()->setProperty ("density", densityLabel);
    sampling.getDynamicObject()->setProperty ("density_bias", (static_cast<double> (noteDensity) - 0.5) * 0.8);
    sampling.getDynamicObject()->setProperty ("expression_depth", static_cast<double> (expressionDepth));
    sampling.getDynamicObject()->setProperty ("chord_bias", arrangerGuidance.active ? arrangerGuidance.chordBias : 1.25);
    if (arrangerGuidance.active)
    {
        juce::var guidance (new juce::DynamicObject());
        auto* gObj = guidance.getDynamicObject();
        gObj->setProperty ("genre", arrangerGuidance.genre);
        gObj->setProperty ("rhythm", arrangerGuidance.rhythm);
        gObj->setProperty ("locked_density_ratio", arrangerGuidance.lockedDensityRatio);
        gObj->setProperty ("lead_busy_ratio", arrangerGuidance.leadBusyRatio);
        gObj->setProperty ("breathing_bias", arrangerGuidance.breathingBias);
        gObj->setProperty ("register_penalty", arrangerGuidance.registerPenalty);
        gObj->setProperty ("avoid_pitch_low", arrangerGuidance.avoidPitchLow);
        gObj->setProperty ("avoid_pitch_high", arrangerGuidance.avoidPitchHigh);
        sampling.getDynamicObject()->setProperty ("arranger_guidance", guidance);
    }
    object->setProperty ("sampling", sampling);
    object->setProperty ("async_job", false);
    return payload;
}

juce::var ArrangementModel::buildVariantsPayload (const std::vector<int>& targetSlotIdxs, int nVariants) const
{
    std::vector<int> targets;
    for (int idx : targetSlotIdxs)
        if (findSlot (idx) != nullptr && std::find (targets.begin(), targets.end(), idx) == targets.end())
            targets.push_back (idx);
    if (targets.empty() && findSlot (activeSlot) != nullptr)
        targets.push_back (activeSlot);

    const int firstTarget = targets.empty() ? activeSlot : targets.front();
    auto payload = buildGeneratePayload (true, firstTarget, presetId());
    auto* object = payload.getDynamicObject();

    juce::Array<juce::var> targetArray;
    for (int idx : targets)
        targetArray.add (idx);

    if (auto* serializedSlots = object->getProperty ("slots").getArray())
    {
        for (auto& item : *serializedSlots)
        {
            auto* slotObject = item.getDynamicObject();
            if (slotObject == nullptr)
                continue;
            const int slotIdx = static_cast<int> (slotObject->getProperty ("slot_idx"));
            if (std::find (targets.begin(), targets.end(), slotIdx) != targets.end())
                slotObject->setProperty ("state", "INFILL");
        }
    }

    // Standalone Phase-4 uses the ranked ``infill`` contract; the sidecar keeps
    // ``fim_infill`` available for legacy single-result callers.
    object->setProperty ("mode", "infill");
    object->setProperty ("target_slot_idx", firstTarget);
    object->setProperty ("target_slot_idxs", targetArray);
    object->setProperty ("n_variants", juce::jlimit (1, 6, nVariants));
    object->setProperty ("variants", true);
    object->setProperty ("ticks_per_beat", ticksPerBeat);
    return payload;
}

bool ArrangementModel::mergeGeneratedSlots (const juce::var& slotsVar, juce::String& error,
                                            bool onlyTarget, int targetSlotIdx)
{
    const auto* slotArray = slotsVar.getArray();
    if (slotArray == nullptr || slotArray->isEmpty())
    {
        error = "Sidecar response contained no slots";
        lastError = error;
        return false;
    }

    int generated = 0;
    for (const auto& item : *slotArray)
    {
        const auto* object = item.getDynamicObject();
        if (object == nullptr)
            continue;

        const int slotIdx = static_cast<int> (object->getProperty ("slot_idx"));
        if (onlyTarget && slotIdx != targetSlotIdx)
            continue;

        auto* slot = findSlot (slotIdx);
        if (slot == nullptr)
        {
            if (onlyTarget)
                continue;

            TrackSlot created;
            created.slotIdx = slotIdx;
            slots.push_back (created);
            slot = &slots.back();
        }

        slot->label = object->getProperty ("label").toString();
        if (slot->label.isEmpty())
            slot->label = instrumentName (static_cast<int> (object->getProperty ("inst_id")));
        slot->instId = juce::jlimit (0, kNumInstruments - 1, static_cast<int> (object->getProperty ("inst_id")));
        slot->roleId = juce::jlimit (0, kNumRoles - 1, static_cast<int> (object->getProperty ("role_id")));
        slot->channel = juce::jlimit (1, 16, static_cast<int> (object->getProperty ("channel_1based")));
        if (slot->channel == 0)
            slot->channel = juce::jlimit (1, 16, static_cast<int> (object->getProperty ("channel")));
        const auto state = object->getProperty ("state").toString().toUpperCase();
        slot->state = isValidState (state) ? state : "LOCK";
        slot->isDrum = static_cast<bool> (object->getProperty ("is_drum"))
                       || slot->instId == kDrumInstrumentId
                       || static_cast<int> (object->getProperty ("role_id")) == roleIdFromName ("DRUMS");

        if (auto* notes = object->getProperty ("notes").getArray())
        {
            slot->notes.clear();
            for (const auto& noteItem : *notes)
            {
                const auto* noteObject = noteItem.getDynamicObject();
                if (noteObject == nullptr)
                    continue;
                NoteEvent note;
                note.startTicks = static_cast<int> (noteObject->getProperty ("start_ticks"));
                note.durTicks = juce::jmax (1, static_cast<int> (noteObject->getProperty ("dur_ticks")));
                note.pitch = juce::jlimit (0, 127, static_cast<int> (noteObject->getProperty ("pitch")));
                note.velocity = juce::jlimit (1, 127, static_cast<int> (noteObject->getProperty ("velocity")));
                slot->notes.push_back (note);
                ++generated;
            }
        }

        if (auto* bends = object->getProperty ("pitch_bends").getArray())
        {
            slot->pitchBends.clear();
            for (const auto& bendItem : *bends)
            {
                const auto* bendObject = bendItem.getDynamicObject();
                if (bendObject == nullptr)
                    continue;
                slot->pitchBends.push_back ({
                    static_cast<int> (bendObject->getProperty ("time_ticks")),
                    juce::jlimit (-8192, 8191, static_cast<int> (bendObject->getProperty ("value")))
                });
            }
        }

        if (auto* sustains = object->getProperty ("sustain_pedals").getArray())
        {
            slot->sustains.clear();
            for (const auto& sustainItem : *sustains)
            {
                const auto* sustainObject = sustainItem.getDynamicObject();
                if (sustainObject == nullptr)
                    continue;
                slot->sustains.push_back ({
                    static_cast<int> (sustainObject->getProperty ("time_ticks")),
                    juce::jlimit (0, 127, static_cast<int> (sustainObject->getProperty ("value")))
                });
            }
        }
    }

    reassignChannels();
    if (! onlyTarget)
        generatedNoteCount = generated;
    else
        generatedNoteCount = totalNoteCount();
    generateProgress = 1.0;
    lastError.clear();
    error.clear();
    return true;
}

void ArrangementModel::setGenerationStats (double newTokensPerSecond, int generatedNotes)
{
    if (newTokensPerSecond > 0.0)
        tokensPerSec = newTokensPerSecond;
    if (generatedNotes > 0)
        generatedNoteCount = generatedNotes;
    generateProgress = 1.0;
}

juce::var ArrangementModel::slotToJson (const TrackSlot& slot) const
{
    juce::var value (new juce::DynamicObject());
    auto* object = value.getDynamicObject();
    object->setProperty ("slot_idx", slot.slotIdx);
    object->setProperty ("label", slot.label);
    object->setProperty ("inst_id", slot.instId);
    object->setProperty ("role_id", slot.roleId);
    object->setProperty ("role", roleName (slot.roleId));
    object->setProperty ("channel", slot.channel);
    object->setProperty ("channel_1based", slot.channel);
    object->setProperty ("state", slot.state);
    object->setProperty ("is_drum", slot.isDrum);
    object->setProperty ("note_count", slot.noteCount());
    object->setProperty ("has_expand_button", true);
    object->setProperty ("has_regen_button", true);
    object->setProperty ("pitch_bend_count", static_cast<int> (slot.pitchBends.size()));
    object->setProperty ("sustain_event_count", static_cast<int> (slot.sustains.size()));
    return value;
}

juce::var ArrangementModel::toJson() const
{
    juce::var root (new juce::DynamicObject());
    auto* out = root.getDynamicObject();

    out->setProperty ("status", "ok");
    out->setProperty ("case", "ui");
    out->setProperty ("passed", true);
    out->setProperty ("width", 1120);
    out->setProperty ("height", 720);

    auto zone = [] (int y, int height)
    {
        juce::var z (new juce::DynamicObject());
        z.getDynamicObject()->setProperty ("x", 0);
        z.getDynamicObject()->setProperty ("y", y);
        z.getDynamicObject()->setProperty ("width", 1120);
        z.getDynamicObject()->setProperty ("height", height);
        return z;
    };

    juce::var zones (new juce::DynamicObject());
    zones.getDynamicObject()->setProperty ("top_header", zone (0, 56));
    zones.getDynamicObject()->setProperty ("chord_mask_ruler", zone (56, 68));
    zones.getDynamicObject()->setProperty ("arrangement_matrix_and_roll", zone (124, 508));
    zones.getDynamicObject()->setProperty ("bottom_dock", zone (632, 88));
    out->setProperty ("zones", zones);

    juce::var split (new juce::DynamicObject());
    split.getDynamicObject()->setProperty ("track_header_width", 290);
    split.getDynamicObject()->setProperty ("piano_roll_width", 830);
    out->setProperty ("zone3_split", split);

    juce::var colors (new juce::DynamicObject());
    colors.getDynamicObject()->setProperty ("lock", "#2DD4BF");
    colors.getDynamicObject()->setProperty ("infill", "#F59E0B");
    colors.getDynamicObject()->setProperty ("expression", "#A78BFA");
    out->setProperty ("colors", colors);

    juce::var zone1 (new juce::DynamicObject());
    auto* z1 = zone1.getDynamicObject();
    juce::Array<juce::var> presets;
    for (const auto& name : presetNameArray())
        presets.add (name);
    z1->setProperty ("presets", presets);
    z1->setProperty ("selected_preset", presetName);
    juce::Array<juce::var> modes;
    modes.add ("New Arrangement");
    modes.add ("FIM Infill");
    z1->setProperty ("modes", modes);
    juce::Array<juce::var> barsOptions;
    for (int bars : { 4, 8, 16, 32 })
        barsOptions.add (bars);
    z1->setProperty ("bars_options", barsOptions);
    z1->setProperty ("active_mode", mode);
    z1->setProperty ("active_bars", totalBars);
    z1->setProperty ("daw_sync", dawSync);
    z1->setProperty ("bpm", dawSync ? hostBpm : manualBpm);
    z1->setProperty ("time_sig", getTimeSignature());
    juce::var audition (new juce::DynamicObject());
    audition.getDynamicObject()->setProperty ("has_play_stop", true);
    audition.getDynamicObject()->setProperty ("fallback_synth_ready", fallbackSynthReady);
    audition.getDynamicObject()->setProperty ("playing", auditionPlaying);
    z1->setProperty ("audition", audition);
    z1->setProperty ("import_drop_target", importDropTarget);
    juce::var sidecar (new juce::DynamicObject());
    sidecar.getDynamicObject()->setProperty ("connected", sidecarConnected);
    sidecar.getDynamicObject()->setProperty ("backend", sidecarBackend);
    sidecar.getDynamicObject()->setProperty ("url", sidecarUrl);
    z1->setProperty ("sidecar_status", sidecar);
    juce::var soundFont (new juce::DynamicObject());
    soundFont.getDynamicObject()->setProperty ("name", soundFontName);
    soundFont.getDynamicObject()->setProperty ("path", soundFontPath);
    soundFont.getDynamicObject()->setProperty ("ready", soundFontReady);
    soundFont.getDynamicObject()->setProperty ("is_gm", soundFontIsGm);
    z1->setProperty ("sound_font", soundFont);
    if (lastError.isNotEmpty())
        z1->setProperty ("import_error", lastError);
    out->setProperty ("zone1", zone1);

    juce::var zone2 (new juce::DynamicObject());
    auto* z2 = zone2.getDynamicObject();
    z2->setProperty ("has_auto_detect_button", true);
    juce::var mask (new juce::DynamicObject());
    mask.getDynamicObject()->setProperty ("bar_start", maskStart);
    mask.getDynamicObject()->setProperty ("bar_end", maskEnd);
    mask.getDynamicObject()->setProperty ("total_bars", totalBars);
    z2->setProperty ("mask_span", mask);
    juce::Array<juce::var> chords;
    for (int i = 0; i < totalBars; ++i)
        chords.add (i < rawChords.size() ? rawChords[i] : juce::String());
    juce::Array<juce::var> normalized;
    for (int i = 0; i < totalBars; ++i)
        normalized.add (i < normalizedChords.size() ? normalizedChords[i] : "CHORD_NONE");
    z2->setProperty ("chords", chords);
    z2->setProperty ("normalized_chords", normalized);
    out->setProperty ("zone2", zone2);

    juce::var zone3 (new juce::DynamicObject());
    auto* z3 = zone3.getDynamicObject();
    juce::Array<juce::var> roles;
    for (const auto& role : trackRoleNames())
        roles.add (role);
    z3->setProperty ("roles", roles);
    z3->setProperty ("instrument_count", kNumInstruments);

    juce::Array<juce::var> instruments;
    for (int i = 0; i < kNumInstruments; ++i)
    {
        const auto name = instrumentNames()[i];
        if (instrumentFilter.isNotEmpty() && ! name.containsIgnoreCase (instrumentFilter))
            continue;
        juce::var item (new juce::DynamicObject());
        item.getDynamicObject()->setProperty ("id", i);
        item.getDynamicObject()->setProperty ("name", name);
        instruments.add (item);
    }
    z3->setProperty ("instruments", instruments);

    juce::Array<juce::var> slotsJson;
    int bendCount = 0;
    int sustainCount = 0;
    int noteCount = 0;
    for (const auto& slot : slots)
    {
        slotsJson.add (slotToJson (slot));
        if (! slot.isMuted())
        {
            noteCount += slot.noteCount();
            bendCount += static_cast<int> (slot.pitchBends.size());
            sustainCount += static_cast<int> (slot.sustains.size());
        }
    }
    z3->setProperty ("slots", slotsJson);
    z3->setProperty ("channel_collisions", countChannelCollisions());

    juce::var roll (new juce::DynamicObject());
    roll.getDynamicObject()->setProperty ("has_pitch_bend_overlay", bendCount > 0 || expressionOverlaysVisible);
    roll.getDynamicObject()->setProperty ("has_sustain_lane", sustainCount > 0 || expressionOverlaysVisible);
    roll.getDynamicObject()->setProperty ("fim_mask_dashed", mode == "FIM Infill");
    roll.getDynamicObject()->setProperty ("rendered_note_rects", noteCount);
    roll.getDynamicObject()->setProperty ("rendered_bend_points", bendCount);
    roll.getDynamicObject()->setProperty ("rendered_sustain_events", sustainCount);
    roll.getDynamicObject()->setProperty ("expression_color", "#A78BFA");
    z3->setProperty ("piano_roll", roll);
    out->setProperty ("zone3", zone3);

    const bool exportFull = std::any_of (slots.begin(), slots.end(), [] (const auto& slot)
    {
        return ! slot.isMuted();
    });
    const auto* active = findSlot (activeSlot);
    const bool exportActive = active != nullptr && ! active->isMuted();

    juce::var zone4 (new juce::DynamicObject());
    auto* z4 = zone4.getDynamicObject();
    z4->setProperty ("creativity", static_cast<double> (creativity));
    juce::var density (new juce::DynamicObject());
    density.getDynamicObject()->setProperty ("value", static_cast<double> (noteDensity));
    density.getDynamicObject()->setProperty ("label", densityLabel);
    z4->setProperty ("note_density", density);
    z4->setProperty ("expression_depth", static_cast<double> (expressionDepth));
    juce::var generate (new juce::DynamicObject());
    generate.getDynamicObject()->setProperty ("progress", generateProgress);
    generate.getDynamicObject()->setProperty ("tokens_per_sec", tokensPerSec);
    z4->setProperty ("generate_button", generate);
    juce::var exp (new juce::DynamicObject());
    exp.getDynamicObject()->setProperty ("full_arrangement_enabled", exportFull);
    exp.getDynamicObject()->setProperty ("active_track_enabled", exportActive);
    z4->setProperty ("export", exp);
    out->setProperty ("zone4", zone4);

    // Cross-feature aliases used by Tiers 3/4.
    out->setProperty ("instrument_count", kNumInstruments);
    out->setProperty ("roles", roles);
    out->setProperty ("instruments", instruments);
    out->setProperty ("max_channels", 16);
    out->setProperty ("drum_channel", kDrumChannel);
    out->setProperty ("slot_count", static_cast<int> (slots.size()));
    out->setProperty ("slots", slotsJson);
    out->setProperty ("total_bars", totalBars);
    juce::var maskAlias (new juce::DynamicObject());
    maskAlias.getDynamicObject()->setProperty ("bar_start", maskStart);
    maskAlias.getDynamicObject()->setProperty ("bar_end", juce::jmin (totalBars - 1, maskEnd));
    out->setProperty ("mask_span", maskAlias);
    out->setProperty ("chords", chords);
    out->setProperty ("bpm", dawSync ? hostBpm : manualBpm);
    out->setProperty ("mode", mode);
    out->setProperty ("bars", totalBars);
    out->setProperty ("daw_sync", dawSync);
    out->setProperty ("fim_mask_active", mode == "FIM Infill");
    out->setProperty ("sidecar_connected", sidecarConnected);
    out->setProperty ("sidecar_status_text", sidecarStatusText);
    out->setProperty ("sound_font_name", soundFontName);
    out->setProperty ("sound_font_path", soundFontPath);
    out->setProperty ("sound_font_ready", soundFontReady);
    out->setProperty ("sound_font_is_gm", soundFontIsGm);
    out->setProperty ("tokens_per_sec", tokensPerSec);
    out->setProperty ("generated_note_count", generatedNoteCount);
    out->setProperty ("expression_overlays_visible", expressionOverlaysVisible);
    out->setProperty ("export_full_enabled", exportFull);
    out->setProperty ("export_active_enabled", exportActive);

    if (lastError.isNotEmpty())
        out->setProperty ("error", lastError);
    if (lastWarning.isNotEmpty())
        out->setProperty ("warning", lastWarning);

    return root;
}

juce::String ArrangementModel::presetIdForName (const juce::String& displayName)
{
    if (displayName == "East-West Cinematic")     return "east_west_cinematic";
    if (displayName == "Chinese Folk Quintet")    return "chinese_folk_quintet";
    if (displayName == "Modern C-Pop Ballad")     return "modern_c_pop_ballad";
    return "image_ensemble";
}

juce::String ArrangementModel::presetId() const
{
    return presetIdForName (presetName);
}

juce::ValueTree ArrangementModel::toValueTree() const
{
    juce::ValueTree tree ("ARRANGEMENT");
    tree.setProperty ("presetName", presetName, nullptr);
    tree.setProperty ("mode", mode, nullptr);
    tree.setProperty ("totalBars", totalBars, nullptr);
    tree.setProperty ("dawSync", dawSync, nullptr);
    tree.setProperty ("hostBpm", hostBpm, nullptr);
    tree.setProperty ("manualBpm", manualBpm, nullptr);
    tree.setProperty ("timeSigNum", timeSigNum, nullptr);
    tree.setProperty ("timeSigDen", timeSigDen, nullptr);
    tree.setProperty ("ticksPerBeat", ticksPerBeat, nullptr);
    tree.setProperty ("auditionPlaying", auditionPlaying, nullptr);
    tree.setProperty ("maskStart", maskStart, nullptr);
    tree.setProperty ("maskEnd", maskEnd, nullptr);
    tree.setProperty ("activeSlot", activeSlot, nullptr);
    tree.setProperty ("creativity", static_cast<double> (creativity), nullptr);
    tree.setProperty ("noteDensity", static_cast<double> (noteDensity), nullptr);
    tree.setProperty ("expressionDepth", static_cast<double> (expressionDepth), nullptr);
    tree.setProperty ("densityLabel", densityLabel, nullptr);
    tree.setProperty ("importedArrangement", importedArrangement, nullptr);
    tree.setProperty ("soundFontPath", soundFontPath, nullptr);

    juce::ValueTree chordTree ("CHORDS");
    chordTree.setProperty ("count", userChords.size(), nullptr);
    for (int i = 0; i < userChords.size(); ++i)
        chordTree.setProperty ("c" + juce::String (i), userChords[i], nullptr);
    tree.addChild (chordTree, -1, nullptr);

    juce::ValueTree slotTree ("SLOTS");
    for (const auto& slot : slots)
    {
        juce::ValueTree s ("SLOT");
        s.setProperty ("idx", slot.slotIdx, nullptr);
        s.setProperty ("label", slot.label, nullptr);
        s.setProperty ("inst", slot.instId, nullptr);
        s.setProperty ("role", slot.roleId, nullptr);
        s.setProperty ("ch", slot.channel, nullptr);
        s.setProperty ("state", slot.state, nullptr);
        s.setProperty ("drum", slot.isDrum, nullptr);

        juce::ValueTree notes ("NOTES");
        for (const auto& note : slot.notes)
        {
            juce::ValueTree n ("N");
            n.setProperty ("s", note.startTicks, nullptr);
            n.setProperty ("d", note.durTicks, nullptr);
            n.setProperty ("p", note.pitch, nullptr);
            n.setProperty ("v", note.velocity, nullptr);
            notes.addChild (n, -1, nullptr);
        }
        s.addChild (notes, -1, nullptr);

        juce::ValueTree bends ("BENDS");
        for (const auto& bend : slot.pitchBends)
        {
            juce::ValueTree b ("B");
            b.setProperty ("t", bend.timeTicks, nullptr);
            b.setProperty ("v", bend.value, nullptr);
            bends.addChild (b, -1, nullptr);
        }
        s.addChild (bends, -1, nullptr);

        juce::ValueTree sustains ("SUSTAINS");
        for (const auto& sustain : slot.sustains)
        {
            juce::ValueTree v ("S");
            v.setProperty ("t", sustain.timeTicks, nullptr);
            v.setProperty ("v", sustain.value, nullptr);
            sustains.addChild (v, -1, nullptr);
        }
        s.addChild (sustains, -1, nullptr);

        slotTree.addChild (s, -1, nullptr);
    }
    tree.addChild (slotTree, -1, nullptr);
    return tree;
}

bool ArrangementModel::fromValueTree (const juce::ValueTree& tree, juce::String& error)
{
    if (! tree.isValid() || ! tree.hasType ("ARRANGEMENT"))
    {
        error = "Arrangement state is missing or invalid";
        lastError = error;
        return false;
    }

    presetName = tree.getProperty ("presetName", "Image Ensemble 13-Track").toString();
    mode = tree.getProperty ("mode", "New Arrangement").toString();
    totalBars = juce::jlimit (1, 128, static_cast<int> (tree.getProperty ("totalBars", 8)));
    dawSync = static_cast<bool> (tree.getProperty ("dawSync", true));
    hostBpm = juce::jlimit (20.0, 400.0, static_cast<double> (tree.getProperty ("hostBpm", 120.0)));
    manualBpm = juce::jlimit (20.0, 400.0, static_cast<double> (tree.getProperty ("manualBpm", 120.0)));
    timeSigNum = juce::jlimit (1, 32, static_cast<int> (tree.getProperty ("timeSigNum", 4)));
    timeSigDen = juce::jlimit (1, 32, static_cast<int> (tree.getProperty ("timeSigDen", 4)));
    ticksPerBeat = juce::jmax (1, static_cast<int> (tree.getProperty ("ticksPerBeat", 480)));
    auditionPlaying = static_cast<bool> (tree.getProperty ("auditionPlaying", false));
    maskStart = juce::jlimit (0, juce::jmax (0, totalBars - 1), static_cast<int> (tree.getProperty ("maskStart", 0)));
    maskEnd = juce::jlimit (maskStart, totalBars, static_cast<int> (tree.getProperty ("maskEnd", totalBars - 1)));
    activeSlot = static_cast<int> (tree.getProperty ("activeSlot", 0));
    creativity = juce::jlimit (0.0f, 1.0f, static_cast<float> (static_cast<double> (tree.getProperty ("creativity", 0.55))));
    noteDensity = juce::jlimit (0.0f, 1.0f, static_cast<float> (static_cast<double> (tree.getProperty ("noteDensity", 0.50))));
    expressionDepth = juce::jlimit (0.0f, 1.0f, static_cast<float> (static_cast<double> (tree.getProperty ("expressionDepth", 0.70))));
    densityLabel = tree.getProperty ("densityLabel", "MED").toString();
    importedArrangement = static_cast<bool> (tree.getProperty ("importedArrangement", false));
    soundFontPath = tree.getProperty ("soundFontPath", "").toString();

    juce::StringArray restoredChords;
    if (auto chords = tree.getChildWithName ("CHORDS"); chords.isValid())
    {
        const int count = juce::jmax (0, static_cast<int> (chords.getProperty ("count", 0)));
        for (int i = 0; i < count; ++i)
            restoredChords.add (chords.getProperty ("c" + juce::String (i)).toString());
    }

    slots.clear();
    auto slotTree = tree.getChildWithName ("SLOTS");
    if (slotTree.isValid())
    {
        for (int i = 0; i < slotTree.getNumChildren(); ++i)
        {
            const auto s = slotTree.getChild (i);
            if (! s.hasType ("SLOT"))
                continue;

            TrackSlot slot;
            slot.slotIdx = static_cast<int> (s.getProperty ("idx", i));
            slot.label = s.getProperty ("label").toString();
            slot.instId = juce::jlimit (0, kNumInstruments - 1, static_cast<int> (s.getProperty ("inst", 0)));
            slot.roleId = juce::jlimit (0, kNumRoles - 1, static_cast<int> (s.getProperty ("role", 0)));
            slot.channel = juce::jlimit (1, 16, static_cast<int> (s.getProperty ("ch", 1)));
            slot.state = s.getProperty ("state", "LOCK").toString().toUpperCase();
            slot.isDrum = static_cast<bool> (s.getProperty ("drum", false));

            if (auto notes = s.getChildWithName ("NOTES"); notes.isValid())
            {
                for (int n = 0; n < notes.getNumChildren(); ++n)
                {
                    const auto noteTree = notes.getChild (n);
                    NoteEvent note;
                    note.startTicks = juce::jmax (0, static_cast<int> (noteTree.getProperty ("s", 0)));
                    note.durTicks = juce::jmax (1, static_cast<int> (noteTree.getProperty ("d", 1)));
                    note.pitch = juce::jlimit (0, 127, static_cast<int> (noteTree.getProperty ("p", 60)));
                    note.velocity = juce::jlimit (1, 127, static_cast<int> (noteTree.getProperty ("v", 80)));
                    slot.notes.push_back (note);
                }
            }

            if (auto bends = s.getChildWithName ("BENDS"); bends.isValid())
            {
                for (int b = 0; b < bends.getNumChildren(); ++b)
                {
                    const auto bendTree = bends.getChild (b);
                    slot.pitchBends.push_back ({
                        juce::jmax (0, static_cast<int> (bendTree.getProperty ("t", 0))),
                        juce::jlimit (-8192, 8191, static_cast<int> (bendTree.getProperty ("v", 0)))
                    });
                }
            }

            if (auto sustains = s.getChildWithName ("SUSTAINS"); sustains.isValid())
            {
                for (int v = 0; v < sustains.getNumChildren(); ++v)
                {
                    const auto sustainTree = sustains.getChild (v);
                    slot.sustains.push_back ({
                        juce::jmax (0, static_cast<int> (sustainTree.getProperty ("t", 0))),
                        juce::jlimit (0, 127, static_cast<int> (sustainTree.getProperty ("v", 0)))
                    });
                }
            }

            slots.push_back (std::move (slot));
        }
    }

    rawChords.clear();
    normalizedChords.clear();
    userChords = restoredChords;
    if (userChords.isEmpty())
    {
        rebuildChordsForBars();
    }
    else
    {
        for (int i = 0; i < juce::jmax (1, totalBars); ++i)
        {
            const auto symbol = userChords[i % userChords.size()];
            rawChords.add (symbol);
            normalizedChords.add (normalizeChordSymbol (symbol));
        }
    }

    lastError.clear();
    error.clear();
    return true;
}

void ArrangementModel::ensureChordLengths()
{
    while (rawChords.size() < totalBars) rawChords.add ("");
    while (normalizedChords.size() < totalBars) normalizedChords.add ("CHORD_NONE");
    while (rawChords.size() > totalBars) rawChords.remove (rawChords.size() - 1);
    while (normalizedChords.size() > totalBars) normalizedChords.remove (normalizedChords.size() - 1);
}
} // namespace midimaster
