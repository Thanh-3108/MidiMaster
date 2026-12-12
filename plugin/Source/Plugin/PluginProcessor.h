#pragma once

#include <juce_audio_processors/juce_audio_processors.h>
#include "Core/ArrangementModel.h"
#include <array>
#include <atomic>
#include <vector>
#include <mutex>

struct tsf;

class MidiMasterAudioProcessor final : public juce::AudioProcessor
{
public:
    MidiMasterAudioProcessor();
    ~MidiMasterAudioProcessor() override;

    void prepareToPlay (double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;

    bool isBusesLayoutSupported (const BusesLayout& layouts) const override;
    void processBlock (juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override;

    const juce::String getName() const override;

    bool acceptsMidi() const override;
    bool producesMidi() const override;
    bool isMidiEffect() const override;
    double getTailLengthSeconds() const override;

    int getNumPrograms() override;
    int getCurrentProgram() override;
    void setCurrentProgram (int index) override;
    const juce::String getProgramName (int index) override;
    void changeProgramName (int index, const juce::String& newName) override;

    void getStateInformation (juce::MemoryBlock& destData) override;
    void setStateInformation (const void* data, int sizeInBytes) override;

    juce::AudioProcessorValueTreeState& getAPVTS() noexcept { return apvts; }
    static juce::AudioProcessorValueTreeState::ParameterLayout createParameterLayout();

    midimaster::ArrangementModel& getArrangement() noexcept { return arrangement; }
    const midimaster::ArrangementModel& getArrangement() const noexcept { return arrangement; }

    int getActiveVoiceCount() const noexcept { return activeVoiceCount.load (std::memory_order_relaxed); }

    bool loadBundledSoundFont();
    bool loadSoundFontFromFile (const juce::File& file);
    void clearSoundFont() noexcept;
    bool isSf2Loaded() const noexcept { return sf2Loaded.load (std::memory_order_acquire); }
    bool isSf2EngineReady() const noexcept
    {
        return isSf2Loaded() && ! forceFallback.load (std::memory_order_relaxed);
    }
    bool isGmSoundFontLoaded() const noexcept { return sf2GmLoaded.load (std::memory_order_acquire); }
    juce::String getSoundFontName() const;
    int getSoundFontPresetCount() const noexcept { return currentSf2PresetCount.load (std::memory_order_acquire); }
    void setForceFallbackSynth (bool shouldForce) noexcept
    {
        forceFallback.store (shouldForce, std::memory_order_relaxed);
    }

    struct CapturedMidiEvent
    {
        int channel = 1;
        int note = 60;
        int velocity = 80;
        int tickPos = 0;
        bool isNoteOn = true;
    };
    int getCapturedMidiCount() const noexcept
    {
        const auto w = liveMidiWriteIndex.load (std::memory_order_acquire);
        const auto r = liveMidiReadIndex.load (std::memory_order_relaxed);
        return static_cast<int> (w >= r ? (w - r) : 0);
    }
    void clearCapturedMidi() noexcept
    {
        liveMidiReadIndex.store (liveMidiWriteIndex.load (std::memory_order_acquire), std::memory_order_release);
        liveSampleCursor = 0;
    }
    int drainCapturedMidi (std::vector<CapturedMidiEvent>& out);

    /** Enqueue a generated MIDI note from a worker thread for the next processBlock. */
    bool enqueueWorkerMidiNote (int channel, int note, int velocity, bool isNoteOn,
                                int sampleOffset = 0) noexcept;
    bool enqueueWorkerProgramChange (int channel, int program, int sampleOffset = 0) noexcept;
    bool enqueueWorkerAllNotesOff (int sampleOffset = 0) noexcept;
    int getWorkerMidiConsumedCount() const noexcept { return workerMidiConsumedCount.load (std::memory_order_relaxed); }
    uint64_t getPendingWorkerMidiCount() const noexcept
    {
        return workerMidiWriteIndex.load (std::memory_order_acquire)
               - workerMidiReadIndex.load (std::memory_order_acquire);
    }

    // Lock-free transport snapshot populated from AudioPlayHead in processBlock
    double getLastHostBpm() const noexcept { return hostBpm.load (std::memory_order_relaxed); }
    bool isHostPlaying() const noexcept { return hostPlaying.load (std::memory_order_relaxed); }
    int getLastHostTimeSigNumerator() const noexcept { return hostTimeSigNum.load (std::memory_order_relaxed); }
    int getLastHostTimeSigDenominator() const noexcept { return hostTimeSigDen.load (std::memory_order_relaxed); }

private:
    juce::AudioProcessorValueTreeState apvts;
    midimaster::ArrangementModel arrangement;

    struct Voice
    {
        bool active = false;
        bool releasing = false;
        int note = -1;
        double phase = 0.0;
        double phaseInc = 0.0;
        float level = 0.0f;
        float releaseGain = 1.0f;
    };

    static constexpr int maxVoices = 32;
    std::array<Voice, maxVoices> voices;
    std::atomic<int> activeVoiceCount { 0 };
    double currentSampleRateValue = 44100.0;

    struct QueuedMidiEvent
    {
        enum class Kind { NoteOn, NoteOff, ProgramChange, AllNotesOff };
        Kind kind = Kind::NoteOn;
        int channel = 1;
        int note = 60;
        int velocity = 80;
        int program = 0;
        int sampleOffset = 0;
    };
    static constexpr uint64_t workerMidiCapacity = 1024;
    std::array<QueuedMidiEvent, workerMidiCapacity> workerMidiQueue {};
    std::atomic<uint64_t> workerMidiWriteIndex { 0 };
    std::atomic<uint64_t> workerMidiReadIndex { 0 };
    std::atomic<int> workerMidiConsumedCount { 0 };

    bool enqueueWorkerEvent (const QueuedMidiEvent& event) noexcept;
    bool popWorkerMidiEvent (QueuedMidiEvent& event) noexcept;
    void pushCapturedMidiEvent (int channel, int note, int velocity, int tickPos, bool isNoteOn) noexcept;
    bool configureSoundFontOutput (tsf* synth, double sampleRate) noexcept;
    struct SoundFontState;
    void adoptPendingSoundFont() noexcept;
    void publishSoundFont (SoundFontState* state) noexcept;
    static void destroySoundFont (SoundFontState* state) noexcept;
    bool installSoundFont (tsf* loaded, const juce::String& name, bool isGm);
    void startVoice (int note, int velocity, int channel);
    void stopVoice (int note, int channel);
    void stopAllVoices();
    void renderVoices (juce::AudioBuffer<float>& buffer, int startSample, int numSamples);
    void handleMidiMessage (const juce::MidiMessage& message);

    std::atomic<double> currentSampleRate { 44100.0 };
    std::atomic<double> hostBpm { 120.0 };
    std::atomic<bool> hostPlaying { false };
    std::atomic<int> hostTimeSigNum { 4 };
    std::atomic<int> hostTimeSigDen { 4 };

    struct SoundFontState { tsf* synth = nullptr; SoundFontState* next = nullptr; };
    SoundFontState clearMarker;
    std::atomic<SoundFontState*> pendingSoundFont { nullptr };
    std::atomic<SoundFontState*> retiredSoundFonts { nullptr };
    SoundFontState* activeSoundFont = nullptr; // Audio thread (or stopped host) only.
    tsf* sf2Synth = nullptr;
    mutable std::mutex soundFontMutex; // Control-side publication and metadata only.
    std::vector<float> sf2InterleavedBuffer;
    std::atomic<bool> forceFallback { false };
    std::atomic<bool> sf2Loaded { false };
    std::atomic<bool> sf2GmLoaded { false };
    std::atomic<int> currentSf2PresetCount { 0 };
    juce::String currentSf2Name { "None" };

    static constexpr uint64_t liveMidiCapacity = 4096;
    std::vector<CapturedMidiEvent> liveMidiQueue;
    std::atomic<uint64_t> liveMidiWriteIndex { 0 };
    std::atomic<uint64_t> liveMidiReadIndex { 0 };
    uint64_t liveSampleCursor = 0;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (MidiMasterAudioProcessor)
};
