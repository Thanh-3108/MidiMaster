#pragma once

#include <juce_gui_basics/juce_gui_basics.h>
#include "Core/ArrangementModel.h"
#include "Plugin/PluginProcessor.h"
#include <memory>
#include <vector>

/**
    Minimal Standalone workflow:

        Open .mid -> drag a bar range on the ruler -> tick instruments (0-139)
        -> choose 1-6 variants -> Generate -> audition/seek/pause -> Accept -> Export .mid

    LOCK/INFILL/MUTE still exist as the internal sync contract, but they are not
    exposed as per-track operation buttons in this UI. Ticking a row maps it to
    INFILL ("regenerate this instrument in the selected bars"); leaving it clear
    maps to LOCK (keep as context).
*/
class MidiMasterAudioProcessorEditor final : public juce::AudioProcessorEditor,
                                             private juce::Timer
{
public:
    explicit MidiMasterAudioProcessorEditor (MidiMasterAudioProcessor&, bool enableSidecarHealthPoll = true);
    ~MidiMasterAudioProcessorEditor() override;

    void paint (juce::Graphics&) override;
    void resized() override;
    void mouseDown (const juce::MouseEvent&) override;
    void mouseDrag (const juce::MouseEvent&) override;
    void mouseUp (const juce::MouseEvent&) override;

    /** Push ArrangementModel state into the visible controls and repaint. */
    void refreshFromModel();

    midimaster::ArrangementModel& model() noexcept { return audioProcessor.getArrangement(); }
    const midimaster::ArrangementModel& model() const noexcept { return audioProcessor.getArrangement(); }

    // Layout contract shared with the headless UI probe.
    static juce::Rectangle<int> topHeaderBounds();
    static juce::Rectangle<int> chordRulerBounds();
    static juce::Rectangle<int> matrixBounds();
    static juce::Rectangle<int> bottomDockBounds();
    static int trackHeaderWidth() noexcept { return 290; }
    static int pianoRollWidth() noexcept { return 830; }
    static juce::Colour lockColour();
    static juce::Colour infillColour();
    static juce::Colour expressionColour();

    // Counters populated by the last real paint pass (used by the probe).
    int getRenderedNoteRectCount() const noexcept { return renderedNoteRects; }
    int getRenderedBendPointCount() const noexcept { return renderedBendPoints; }
    int getRenderedSustainEventCount() const noexcept { return renderedSustainEvents; }

private:
    struct LayerRow
    {
        int slotIdx = 0;
        juce::ToggleButton tick;
    };

    struct VariantView
    {
        juce::var slots;
        double score = 0.0;
        double temperature = 0.0;
        int notes = 0;
    };

    struct AuditionEvent
    {
        double timeMs = 0.0;
        int order = 0;
        bool isProgram = false;
        bool isNoteOn = false;
        int channel = 1;
        int pitch = 60;
        int velocity = 80;
        int program = 0;
    };

    MidiMasterAudioProcessor& audioProcessor;

    juce::TextButton importButton { "Open .mid" }, soundFontButton { "SoundFont" },
                     exportMidiButton { "Export .mid" }, generateButton { "Generate" },
                     acceptButton { "Accept" }, playButton { "Play" }, stopButton { "Stop" },
                     addInstrumentButton { "+ Add" };
    juce::ComboBox variantCountBox;
    juce::ComboBox addInstrumentBox;
    juce::ComboBox deviceBox;
    juce::Label progressionLabel;
    juce::TextEditor progressionEditor;
    juce::String sidecarRequestedDevice { "auto" };
    juce::String sidecarCheckpointPath;
    juce::String sidecarProfile { "tiny" };
    bool sidecarIsFallback = true;
    bool sidecarCudaAvailable = false;
    bool sidecarDmlAvailable = false;
    bool suppressDeviceSelection = false;
    juce::Label titleLabel, statusLabel, tracksLabel, variantHintLabel;
    juce::TextButton variantButtons[6];
    std::vector<std::unique_ptr<LayerRow>> layerRows;
    std::vector<VariantView> variants;
    std::vector<midimaster::TrackSlot> exportSlots;
    bool previewActive = false;
    unsigned generationRevision = 0;

    juce::File sourceMidi;
    std::unique_ptr<juce::FileChooser> fileChooser;

    int renderedNoteRects = 0;
    int renderedBendPoints = 0;
    int renderedSustainEvents = 0;
    int dragAnchorBar = 0;
    int selectedVariant = -1;
    int acceptedVariant = -1;

    std::vector<AuditionEvent> auditionEvents;
    size_t auditionCursor = 0;
    double auditionStartMs = 0.0;
    double auditionEndMs = 0.0;
    double auditionPausedMs = 0.0;
    bool auditioning = false;
    bool scrubDragging = false;

    void syncLayerRows();
    void layoutLayerRows();
    void rebuildVariantButtons();
    void previewVariant (int index);

    void importMidi();
    void exportMidi();
    void generateMidi();
    void addSelectedInstrument();
    void chooseSoundFont();
    void applySoundFontStatus();
    void applySidecarHealth (const juce::var& payload, bool ok, const juce::String& backend);
    void selectDeviceBoxItem (const juce::String& device);
    void changeInferenceDevice();
    void updateStatus (const juce::String& text, juce::Colour colour);
    void paintSlotRows (juce::Graphics&, juce::Rectangle<int> area);
    void paintPianoRoll (juce::Graphics&, juce::Rectangle<int> area);
    void paintChordRuler (juce::Graphics&, juce::Rectangle<int> area);
    void paintVariantDock (juce::Graphics&, juce::Rectangle<int> area);

    void startAudition();
    void stopAudition();
    void seekAudition (double fraction);
    void dispatchAuditionEvent (const AuditionEvent& event);
    void timerCallback() override;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (MidiMasterAudioProcessorEditor)
};
