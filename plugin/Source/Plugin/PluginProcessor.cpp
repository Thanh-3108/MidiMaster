#include "Plugin/PluginProcessor.h"
#include "Plugin/PluginEditor.h"
#include "BinaryData.h"
#define TSF_IMPLEMENTATION
#include "tsf.h"
#include <cmath>

namespace
{
juce::File findBundledGmSoundFont()
{
    juce::StringArray candidates;
    const auto envPath = juce::SystemStats::getEnvironmentVariable ("MIDIMASTER_GM_SF2", {});
    if (envPath.isNotEmpty())
        candidates.add (envPath);

    const auto cwd = juce::File::getCurrentWorkingDirectory();
    candidates.add (cwd.getChildFile ("plugin/assets/GeneralUser-GS.sf2").getFullPathName());
    candidates.add (cwd.getChildFile ("assets/GeneralUser-GS.sf2").getFullPathName());

    const auto exeDir = juce::File::getSpecialLocation (juce::File::currentExecutableFile)
                            .getParentDirectory();
    for (const char* relative : { "GeneralUser-GS.sf2", "assets/GeneralUser-GS.sf2",
                                  "Resources/GeneralUser-GS.sf2", "../Resources/GeneralUser-GS.sf2",
                                  "../../Resources/GeneralUser-GS.sf2" })
        candidates.add (exeDir.getChildFile (relative).getFullPathName());

    candidates.add (juce::File::getSpecialLocation (juce::File::userApplicationDataDirectory)
                        .getChildFile ("MidiMaster/GeneralUser-GS.sf2")
                        .getFullPathName());

    for (const auto& path : candidates)
    {
        const juce::File file (path);
        if (file.existsAsFile() && file.getSize() > 4096)
            return file;
    }
    return {};
}
} // namespace

MidiMasterAudioProcessor::MidiMasterAudioProcessor()
    : AudioProcessor (BusesProperties()
                          .withOutput ("Output", juce::AudioChannelSet::stereo(), true)),
      apvts (*this, nullptr, "MidiMasterState", createParameterLayout()),
      liveMidiQueue (liveMidiCapacity)
{
    loadBundledSoundFont();
}

MidiMasterAudioProcessor::~MidiMasterAudioProcessor()
{
    // The host must have stopped audio callbacks before destruction.
    destroySoundFont (pendingSoundFont.exchange (nullptr));
    destroySoundFont (activeSoundFont);
    auto* retired = retiredSoundFonts.exchange (nullptr);
    while (retired != nullptr)
    {
        auto* next = retired->next;
        destroySoundFont (retired);
        retired = next;
    }
}

juce::AudioProcessorValueTreeState::ParameterLayout MidiMasterAudioProcessor::createParameterLayout()
{
    juce::AudioProcessorValueTreeState::ParameterLayout layout;

    layout.add (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "creativity", 1 },
        "Creativity",
        juce::NormalisableRange<float> (0.0f, 1.0f, 0.01f),
        0.55f));

    layout.add (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "noteDensity", 1 },
        "Note Density",
        juce::NormalisableRange<float> (0.0f, 1.0f, 0.01f),
        0.50f));

    layout.add (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "expressionDepth", 1 },
        "Expression Depth",
        juce::NormalisableRange<float> (0.0f, 1.0f, 0.01f),
        0.70f));

    layout.add (std::make_unique<juce::AudioParameterBool> (
        juce::ParameterID { "dawSync", 1 },
        "DAW Sync",
        true));

    layout.add (std::make_unique<juce::AudioParameterChoice> (
        juce::ParameterID { "bars", 1 },
        "Bars",
        juce::StringArray { "4", "8", "16", "32" },
        1)); // Default: 8 bars

    layout.add (std::make_unique<juce::AudioParameterChoice> (
        juce::ParameterID { "mode", 1 },
        "Mode",
        juce::StringArray { "New Arrangement", "FIM Infill" },
        0));

    return layout;
}

const juce::String MidiMasterAudioProcessor::getName() const
{
    return JucePlugin_Name; // "MidiMaster"
}

bool MidiMasterAudioProcessor::acceptsMidi() const
{
    return true;
}

bool MidiMasterAudioProcessor::producesMidi() const
{
    return true;
}

bool MidiMasterAudioProcessor::isMidiEffect() const
{
    return false;
}

double MidiMasterAudioProcessor::getTailLengthSeconds() const
{
    return 0.0;
}

int MidiMasterAudioProcessor::getNumPrograms() { return 1; }
int MidiMasterAudioProcessor::getCurrentProgram() { return 0; }
void MidiMasterAudioProcessor::setCurrentProgram (int) {}
const juce::String MidiMasterAudioProcessor::getProgramName (int) { return {}; }
void MidiMasterAudioProcessor::changeProgramName (int, const juce::String&) {}

void MidiMasterAudioProcessor::prepareToPlay (double sampleRate, int samplesPerBlock)
{
    currentSampleRate.store (sampleRate, std::memory_order_relaxed);
    currentSampleRateValue = sampleRate > 0.0 ? sampleRate : 44100.0;
    const size_t requiredInterleaved = static_cast<size_t> (juce::jmax (4096, samplesPerBlock) * 2);
    if (sf2InterleavedBuffer.size() < requiredInterleaved)
        sf2InterleavedBuffer.resize (requiredInterleaved, 0.0f);

    adoptPendingSoundFont();
    if (sf2Synth != nullptr)
    {
        for (int ch = 0; ch < 16; ++ch)
            tsf_channel_sounds_off_all (sf2Synth, ch);
        tsf_set_output (sf2Synth, TSF_STEREO_INTERLEAVED,
                        static_cast<int> (juce::jmax (8000.0, currentSampleRateValue)), 0.0f);
    }

    workerMidiReadIndex.store (0, std::memory_order_relaxed);
    workerMidiWriteIndex.store (0, std::memory_order_relaxed);
    workerMidiConsumedCount.store (0, std::memory_order_relaxed);
    clearCapturedMidi();
    stopAllVoices();
}

bool MidiMasterAudioProcessor::configureSoundFontOutput (tsf* synth, double sampleRate) noexcept
{
    tsf_set_output (synth, TSF_STEREO_INTERLEAVED, static_cast<int> (juce::jmax (8000.0, sampleRate)), 0.0f);
    if (! tsf_set_max_voices (synth, 64))
        return false;
    // Allocate every MIDI channel before the synth becomes visible to audio.
    for (int ch = 0; ch < 16; ++ch)
        if (! tsf_channel_set_presetindex (synth, ch, 0))
            return false;
    for (int ch = 0; ch < 16; ++ch)
        tsf_channel_set_presetnumber (synth, ch, 0, ch == 9 ? 1 : 0);
    return true;
}

void MidiMasterAudioProcessor::destroySoundFont (SoundFontState* state) noexcept
{
    if (state != nullptr && state->synth != nullptr)
    {
        tsf_close (state->synth);
        delete state;
    }
}

void MidiMasterAudioProcessor::publishSoundFont (SoundFontState* state) noexcept
{
    // Called under soundFontMutex, never by the audio callback.
    auto* previous = pendingSoundFont.exchange (state, std::memory_order_acq_rel);
    destroySoundFont (previous);
    auto* retired = retiredSoundFonts.exchange (nullptr, std::memory_order_acquire);
    while (retired != nullptr)
    {
        auto* next = retired->next;
        destroySoundFont (retired);
        retired = next;
    }
}

void MidiMasterAudioProcessor::adoptPendingSoundFont() noexcept
{
    auto* next = pendingSoundFont.exchange (nullptr, std::memory_order_acq_rel);
    if (next == nullptr)
        return;
    auto* old = activeSoundFont;
    activeSoundFont = next == &clearMarker ? nullptr : next;
    sf2Synth = activeSoundFont != nullptr ? activeSoundFont->synth : nullptr;
    if (sf2Synth != nullptr)
        tsf_set_output (sf2Synth, TSF_STEREO_INTERLEAVED,
                        static_cast<int> (juce::jmax (8000.0, currentSampleRateValue)), 0.0f);
    stopAllVoices();
    if (old != nullptr)
    {
        auto* head = retiredSoundFonts.load (std::memory_order_relaxed);
        do { old->next = head; }
        while (! retiredSoundFonts.compare_exchange_weak (head, old, std::memory_order_release,
                                                          std::memory_order_relaxed));
    }
}

juce::String MidiMasterAudioProcessor::getSoundFontName() const
{
    const std::lock_guard<std::mutex> lock (soundFontMutex);
    return currentSf2Name;
}

void MidiMasterAudioProcessor::clearSoundFont() noexcept
{
    const std::lock_guard<std::mutex> lock (soundFontMutex);
    publishSoundFont (&clearMarker);
    sf2GmLoaded.store (false, std::memory_order_release);
    currentSf2PresetCount.store (0, std::memory_order_release);
    currentSf2Name = "None";
    sf2Loaded.store (false, std::memory_order_release);
}

bool MidiMasterAudioProcessor::installSoundFont (tsf* loaded, const juce::String& name, bool isGm)
{
    if (loaded == nullptr)
        return false;
    const int presetCount = tsf_get_presetcount (loaded);
    if (presetCount <= 0 || ! configureSoundFontOutput (loaded, currentSampleRate.load (std::memory_order_relaxed)))
    {
        tsf_close (loaded);
        return false;
    }
    auto* state = new SoundFontState { loaded, nullptr };
    const std::lock_guard<std::mutex> lock (soundFontMutex);
    publishSoundFont (state);
    sf2GmLoaded.store (isGm, std::memory_order_release);
    currentSf2PresetCount.store (presetCount, std::memory_order_release);
    currentSf2Name = name;
    sf2Loaded.store (true, std::memory_order_release);
    forceFallback.store (false, std::memory_order_relaxed);
    return true;
}
bool MidiMasterAudioProcessor::loadBundledSoundFont()
{
    // Prefer the full GM bank (bundled asset or user override), then the tiny
    // embedded preview so the audition engine still works in a stripped build.
    const auto gmFile = findBundledGmSoundFont();
    if (gmFile.existsAsFile())
    {
        if (auto* loaded = tsf_load_filename (gmFile.getFullPathName().toRawUTF8()))
        {
            if (tsf_get_presetcount (loaded) > 1)
            {
                if (installSoundFont (loaded, gmFile.getFileNameWithoutExtension(), true))
                    return true;
            }
            else
                tsf_close (loaded);
        }
    }

    if (auto* preview = tsf_load_memory (BinaryData::MidiMasterPreview_sf2,
                                         BinaryData::MidiMasterPreview_sf2Size))
    {
        if (installSoundFont (preview, "MidiMaster Preview", false))
            return true;
    }

    clearSoundFont();
    return false;
}

bool MidiMasterAudioProcessor::loadSoundFontFromFile (const juce::File& file)
{
    if (! file.existsAsFile())
    {
        clearSoundFont();
        return false;
    }

    auto* loaded = tsf_load_filename (file.getFullPathName().toRawUTF8());
    if (loaded == nullptr)
    {
        clearSoundFont();
        return false;
    }
    const bool isGm = tsf_get_presetcount (loaded) > 1;
    if (! installSoundFont (loaded, file.getFileNameWithoutExtension(), isGm))
    {
        clearSoundFont();
        return false;
    }
    return true;
}

void MidiMasterAudioProcessor::releaseResources()
{
}

bool MidiMasterAudioProcessor::isBusesLayoutSupported (const BusesLayout& layouts) const
{
    if (layouts.getMainOutputChannelSet() != juce::AudioChannelSet::stereo())
        return false;

    if (! layouts.getMainInputChannelSet().isDisabled())
        return false;

    return true;
}

bool MidiMasterAudioProcessor::enqueueWorkerEvent (const QueuedMidiEvent& event) noexcept
{
    if (event.channel < 1 || event.channel > 16 || event.sampleOffset < 0)
        return false;

    const auto write = workerMidiWriteIndex.load (std::memory_order_relaxed);
    const auto read = workerMidiReadIndex.load (std::memory_order_acquire);
    if (write - read >= workerMidiCapacity)
        return false;

    workerMidiQueue[write % workerMidiCapacity] = event;
    workerMidiWriteIndex.store (write + 1, std::memory_order_release);
    return true;
}

bool MidiMasterAudioProcessor::enqueueWorkerMidiNote (int channel, int note, int velocity,
                                                     bool isNoteOn, int sampleOffset) noexcept
{
    if (note < 0 || note > 127 || velocity < 0 || velocity > 127)
        return false;

    QueuedMidiEvent event;
    event.kind = isNoteOn ? QueuedMidiEvent::Kind::NoteOn : QueuedMidiEvent::Kind::NoteOff;
    event.channel = channel;
    event.note = note;
    event.velocity = velocity;
    event.sampleOffset = sampleOffset;
    return enqueueWorkerEvent (event);
}

bool MidiMasterAudioProcessor::enqueueWorkerProgramChange (int channel, int program, int sampleOffset) noexcept
{
    if (program < 0 || program > 127)
        return false;

    QueuedMidiEvent event;
    event.kind = QueuedMidiEvent::Kind::ProgramChange;
    event.channel = channel;
    event.program = program;
    event.sampleOffset = sampleOffset;
    return enqueueWorkerEvent (event);
}

bool MidiMasterAudioProcessor::enqueueWorkerAllNotesOff (int sampleOffset) noexcept
{
    QueuedMidiEvent event;
    event.kind = QueuedMidiEvent::Kind::AllNotesOff;
    event.channel = 1;
    event.sampleOffset = sampleOffset;
    return enqueueWorkerEvent (event);
}

bool MidiMasterAudioProcessor::popWorkerMidiEvent (QueuedMidiEvent& event) noexcept
{
    const auto read = workerMidiReadIndex.load (std::memory_order_relaxed);
    const auto write = workerMidiWriteIndex.load (std::memory_order_acquire);
    if (read == write)
        return false;

    event = workerMidiQueue[read % workerMidiCapacity];
    workerMidiReadIndex.store (read + 1, std::memory_order_release);
    return true;
}

void MidiMasterAudioProcessor::pushCapturedMidiEvent (int channel, int note, int velocity,
                                                      int tickPos, bool isNoteOn) noexcept
{
    if (channel < 1 || channel > 16 || note < 0 || note > 127 || liveMidiQueue.empty())
        return;
    const auto write = liveMidiWriteIndex.load (std::memory_order_relaxed);
    const auto read = liveMidiReadIndex.load (std::memory_order_acquire);
    if (write - read >= liveMidiCapacity)
        return;
    liveMidiQueue[write % liveMidiCapacity] = { channel, note, velocity, juce::jmax (0, tickPos), isNoteOn };
    liveMidiWriteIndex.store (write + 1, std::memory_order_release);
}

int MidiMasterAudioProcessor::drainCapturedMidi (std::vector<CapturedMidiEvent>& out)
{
    if (liveMidiQueue.empty())
        return 0;
    int count = 0;
    while (true)
    {
        const auto read = liveMidiReadIndex.load (std::memory_order_relaxed);
        const auto write = liveMidiWriteIndex.load (std::memory_order_acquire);
        if (read == write)
            break;
        out.push_back (liveMidiQueue[read % liveMidiCapacity]);
        liveMidiReadIndex.store (read + 1, std::memory_order_release);
        ++count;
    }
    return count;
}

void MidiMasterAudioProcessor::startVoice (int note, int velocity, int channel)
{
    juce::ignoreUnused (channel);
    Voice* slot = nullptr;
    for (auto& voice : voices)
    {
        if (! voice.active)
        {
            slot = &voice;
            break;
        }
    }
    if (slot == nullptr)
        slot = &voices[0];

    // If an identical note is already sounding, retrigger it rather than stacking.
    for (auto& voice : voices)
    {
        if (voice.active && voice.note == note)
        {
            slot = &voice;
            break;
        }
    }

    slot->active = true;
    slot->releasing = false;
    slot->note = note;
    slot->phase = 0.0;
    slot->phaseInc = juce::MathConstants<double>::twoPi
                     * 440.0 * std::pow (2.0, (static_cast<double> (note) - 69.0) / 12.0)
                     / juce::jmax (1.0, currentSampleRateValue);
    slot->level = juce::jlimit (0.02f, 0.16f, 0.16f * (static_cast<float> (juce::jlimit (1, 127, velocity)) / 127.0f));
    slot->releaseGain = 1.0f;
}

void MidiMasterAudioProcessor::stopVoice (int note, int channel)
{
    juce::ignoreUnused (channel);
    for (auto& voice : voices)
    {
        if (voice.active && voice.note == note)
            voice.releasing = true;
    }
}

void MidiMasterAudioProcessor::stopAllVoices()
{
    for (auto& voice : voices)
    {
        voice.active = false;
        voice.releasing = false;
        voice.note = -1;
        voice.releaseGain = 1.0f;
    }
    activeVoiceCount.store (0, std::memory_order_relaxed);
}

void MidiMasterAudioProcessor::handleMidiMessage (const juce::MidiMessage& message)
{
    if (sf2Synth != nullptr && ! forceFallback.load (std::memory_order_relaxed))
    {
        const int ch = juce::jlimit (0, 15, message.getChannel() - 1);
        if (message.isNoteOn())
        {
            tsf_channel_note_on (sf2Synth, ch, message.getNoteNumber(),
                                 static_cast<float> (message.getVelocity()) / 127.0f);
        }
        else if (message.isNoteOff())
        {
            tsf_channel_note_off (sf2Synth, ch, message.getNoteNumber());
        }
        else if (message.isProgramChange())
        {
            tsf_channel_set_presetnumber (sf2Synth, ch, message.getProgramChangeNumber(), ch == 9 ? 1 : 0);
        }
        else if (message.isPitchWheel())
        {
            tsf_channel_set_pitchwheel (sf2Synth, ch, message.getPitchWheelValue());
        }
        else if (message.isAllNotesOff() || message.isAllSoundOff()
                 || (message.isController() && (message.getControllerNumber() == 120 || message.getControllerNumber() == 123)))
        {
            for (int channel = 0; channel < 16; ++channel)
                tsf_channel_sounds_off_all (sf2Synth, channel);
            activeVoiceCount.store (0, std::memory_order_relaxed);
        }
        else if (message.isController())
        {
            tsf_channel_midi_control (sf2Synth, ch, message.getControllerNumber(), message.getControllerValue());
        }
        return;
    }

    if (message.isNoteOn())
    {
        startVoice (message.getNoteNumber(), message.getVelocity(), message.getChannel());
    }
    else if (message.isNoteOff())
    {
        stopVoice (message.getNoteNumber(), message.getChannel());
    }
    else if (message.isAllNotesOff() || message.isAllSoundOff())
    {
        stopAllVoices();
    }
    else if (message.isController() && message.getControllerNumber() == 123)
    {
        stopAllVoices();
    }
}

void MidiMasterAudioProcessor::renderVoices (juce::AudioBuffer<float>& buffer, int startSample, int numSamples)
{
    if (numSamples <= 0)
        return;

    const int numChannels = juce::jmin (2, buffer.getNumChannels());
    if (numChannels <= 0)
        return;

    if (sf2Synth != nullptr && ! forceFallback.load (std::memory_order_relaxed) && ! sf2InterleavedBuffer.empty())
    {
        const int maxChunk = static_cast<int> (sf2InterleavedBuffer.size() / 2);
        int remaining = numSamples;
        int offset = startSample;
        while (remaining > 0)
        {
            const int chunk = juce::jmin (remaining, maxChunk);
            tsf_render_float (sf2Synth, sf2InterleavedBuffer.data(), chunk, 0);
            for (int i = 0; i < chunk; ++i)
            {
                const float l = juce::jlimit (-1.0f, 1.0f, sf2InterleavedBuffer[static_cast<size_t> (i) * 2]);
                const float r = juce::jlimit (-1.0f, 1.0f, sf2InterleavedBuffer[static_cast<size_t> (i) * 2 + 1]);
                buffer.setSample (0, offset + i, l);
                if (numChannels >= 2)
                    buffer.setSample (1, offset + i, r);
            }
            offset += chunk;
            remaining -= chunk;
        }
        activeVoiceCount.store (tsf_active_voice_count (sf2Synth), std::memory_order_relaxed);
        return;
    }

    const float releaseStep = 1.0f / static_cast<float> (juce::jmax (1.0, currentSampleRateValue * 0.08));
    for (int sample = startSample; sample < startSample + numSamples; ++sample)
    {
        float mixed = 0.0f;
        int active = 0;
        for (auto& voice : voices)
        {
            if (! voice.active)
                continue;

            mixed += static_cast<float> (std::sin (voice.phase)) * voice.level * voice.releaseGain;
            voice.phase += voice.phaseInc;
            if (voice.phase > juce::MathConstants<double>::twoPi)
                voice.phase -= juce::MathConstants<double>::twoPi;

            if (voice.releasing)
            {
                voice.releaseGain -= releaseStep;
                if (voice.releaseGain <= 0.0f)
                {
                    voice.active = false;
                    voice.releasing = false;
                    voice.note = -1;
                    voice.releaseGain = 1.0f;
                    continue;
                }
            }
            ++active;
        }

        mixed = juce::jlimit (-1.0f, 1.0f, mixed);
        for (int channel = 0; channel < numChannels; ++channel)
            buffer.setSample (channel, sample, mixed);

        if (sample == startSample + numSamples - 1)
            activeVoiceCount.store (active, std::memory_order_relaxed);
    }
}

void MidiMasterAudioProcessor::processBlock (juce::AudioBuffer<float>& buffer,
                                             juce::MidiBuffer& midiMessages)
{
    juce::ScopedNoDenormals noDenormals;
    adoptPendingSoundFont();

    // Lock-free AudioPlayHead snapshot (Cubase / MuseScore compatible)
    double blockBaseTick = -1.0;
    const double sr = juce::jmax (8000.0, currentSampleRateValue);
    if (auto* ph = getPlayHead())
    {
        if (auto pos = ph->getPosition())
        {
            if (auto bpm = pos->getBpm())
                hostBpm.store (*bpm, std::memory_order_relaxed);

            if (auto timeSig = pos->getTimeSignature())
            {
                hostTimeSigNum.store (timeSig->numerator, std::memory_order_relaxed);
                hostTimeSigDen.store (timeSig->denominator, std::memory_order_relaxed);
            }

            if (auto ppq = pos->getPpqPosition())
                blockBaseTick = juce::jmax (0.0, *ppq * 480.0);

            hostPlaying.store (pos->getIsPlaying(), std::memory_order_relaxed);
        }
    }

    const double bpmNow = juce::jmax (20.0, hostBpm.load (std::memory_order_relaxed));
    const double ticksPerSample = (bpmNow / 60.0) * 480.0 / sr;
    if (blockBaseTick < 0.0)
        blockBaseTick = static_cast<double> (liveSampleCursor) * ticksPerSample;

    buffer.clear();

    const int numSamples = buffer.getNumSamples();
    for (const auto metadata : midiMessages)
    {
        const auto msg = metadata.getMessage();
        if (msg.isNoteOnOrOff())
        {
            const int tickPos = static_cast<int> (std::llround (blockBaseTick + static_cast<double> (metadata.samplePosition) * ticksPerSample));
            pushCapturedMidiEvent (msg.getChannel(), msg.getNoteNumber(), msg.getVelocity(), tickPos, msg.isNoteOn());
        }
    }
    liveSampleCursor += static_cast<uint64_t> (juce::jmax (0, numSamples));
    QueuedMidiEvent queued;
    while (popWorkerMidiEvent (queued))
    {
        workerMidiConsumedCount.fetch_add (1, std::memory_order_relaxed);

        if (queued.kind == QueuedMidiEvent::Kind::AllNotesOff)
        {
            if (sf2Synth != nullptr)
                for (int channel = 0; channel < 16; ++channel)
                    tsf_channel_sounds_off_all (sf2Synth, channel);
            stopAllVoices();
            continue;
        }

        const int eventPos = numSamples > 0 ? juce::jlimit (0, numSamples - 1, queued.sampleOffset) : 0;
        juce::MidiMessage message;
        if (queued.kind == QueuedMidiEvent::Kind::ProgramChange)
            message = juce::MidiMessage::programChange (queued.channel, queued.program);
        else if (queued.kind == QueuedMidiEvent::Kind::NoteOn)
            message = juce::MidiMessage::noteOn (queued.channel, queued.note,
                                                static_cast<juce::uint8> (juce::jlimit (1, 127, queued.velocity)));
        else
            message = juce::MidiMessage::noteOff (queued.channel, queued.note);
        midiMessages.addEvent (message, eventPos);
    }

    int cursor = 0;
    for (const auto metadata : midiMessages)
    {
        const int eventPos = juce::jlimit (0, numSamples, metadata.samplePosition);
        if (eventPos > cursor)
        {
            renderVoices (buffer, cursor, eventPos - cursor);
            cursor = eventPos;
        }
        handleMidiMessage (metadata.getMessage());
    }

    if (cursor < numSamples)
        renderVoices (buffer, cursor, numSamples - cursor);

    // MIDI is left intact for downstream instruments (zero locks, zero allocations).
}

bool MidiMasterAudioProcessor::hasEditor() const
{
    return true;
}

juce::AudioProcessorEditor* MidiMasterAudioProcessor::createEditor()
{
    return new MidiMasterAudioProcessorEditor (*this);
}

void MidiMasterAudioProcessor::getStateInformation (juce::MemoryBlock& destData)
{
    auto state = apvts.copyState();
    if (auto existing = state.getChildWithName ("ARRANGEMENT"); existing.isValid())
        state.removeChild (existing, nullptr);
    state.addChild (arrangement.toValueTree(), -1, nullptr);
    if (auto xml = state.createXml())
        copyXmlToBinary (*xml, destData);
}

void MidiMasterAudioProcessor::setStateInformation (const void* data, int sizeInBytes)
{
    if (data == nullptr || sizeInBytes <= 0)
        return;

    if (auto xmlState = getXmlFromBinary (data, sizeInBytes))
    {
        if (xmlState->hasTagName (apvts.state.getType()))
        {
            auto tree = juce::ValueTree::fromXml (*xmlState);
            juce::ValueTree arrangementTree;
            if (auto child = tree.getChildWithName ("ARRANGEMENT"); child.isValid())
            {
                arrangementTree = child.createCopy();
                tree.removeChild (child, nullptr);
            }

            apvts.replaceState (tree);

            if (arrangementTree.isValid())
            {
                juce::String error;
                arrangement.fromValueTree (arrangementTree, error);
                if (arrangement.soundFontPath.isNotEmpty())
                {
                    const juce::File requested (arrangement.soundFontPath);
                    if (requested.existsAsFile())
                        loadSoundFontFromFile (requested);
                }
            }
            else
            {
                arrangement.resetToDefaults();
            }
        }
    }
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new MidiMasterAudioProcessor();
}
