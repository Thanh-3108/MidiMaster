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
                                             public juce::FileDragAndDropTarget,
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
    void mouseWheelMove (const juce::MouseEvent&, const juce::MouseWheelDetails&) override;
    bool keyPressed (const juce::KeyPress&) override;
    bool isInterestedInFileDrag (const juce::StringArray& files) override;
    void filesDropped (const juce::StringArray& files, int x, int y) override;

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

    class DragMidiButton final : public juce::TextButton
    {
    public:
        explicit DragMidiButton (const juce::String& name) : juce::TextButton (name) {}
        std::function<void()> onDragOut;

        void mouseDrag (const juce::MouseEvent& e) override
        {
            if (! dragStarted && e.getDistanceFromDragStart() >= 6 && onDragOut)
            {
                dragStarted = true;
                onDragOut();
            }
            juce::TextButton::mouseDrag (e);
        }

        void mouseUp (const juce::MouseEvent& e) override
        {
            dragStarted = false;
            juce::TextButton::mouseUp (e);
        }

    private:
        bool dragStarted = false;
    };

    class TransportIconButton final : public juce::Button
    {
    public:
        enum class Icon { PlayPause, Stop };
        TransportIconButton (const juce::String& name, Icon iconType)
            : juce::Button (name), icon (iconType) {}

        void setActive (bool activeNow) noexcept
        {
            if (active != activeNow)
            {
                active = activeNow;
                repaint();
            }
        }

        void paintButton (juce::Graphics& g, bool isMouseOver, bool isButtonDown) override
        {
            auto bounds = getLocalBounds().toFloat().reduced (0.5f);
            const auto accent = icon == Icon::PlayPause ? juce::Colour (0xff34d399) : juce::Colour (0xffa1a1aa);
            auto fill = active ? accent.withAlpha (0.20f) : juce::Colour (0xff18181d);
            if (isButtonDown)
                fill = fill.brighter (0.25f);
            else if (isMouseOver)
                fill = fill.brighter (0.12f);

            g.setColour (fill);
            g.fillRoundedRectangle (bounds, 7.0f);
            g.setColour (active ? accent.withAlpha (0.65f) : juce::Colour (0xff2c2c34));
            g.drawRoundedRectangle (bounds, 7.0f, 1.0f);

            const auto cx = bounds.getCentreX();
            const auto cy = bounds.getCentreY();
            g.setColour (active ? accent : juce::Colour (0xfff4f4f5));

            if (icon == Icon::PlayPause)
            {
                if (active)
                {
                    g.fillRoundedRectangle (cx - 4.5f, cy - 5.5f, 3.2f, 11.0f, 1.0f);
                    g.fillRoundedRectangle (cx + 1.3f, cy - 5.5f, 3.2f, 11.0f, 1.0f);
                }
                else
                {
                    juce::Path tri;
                    tri.addTriangle (cx - 4.0f, cy - 6.0f, cx - 4.0f, cy + 6.0f, cx + 6.0f, cy);
                    g.fillPath (tri);
                }
            }
            else
            {
                g.fillRoundedRectangle (cx - 5.0f, cy - 5.0f, 10.0f, 10.0f, 1.8f);
            }
        }

    private:
        Icon icon;
        bool active = false;
    };

    std::unique_ptr<juce::LookAndFeel> t3LookAndFeel;
    MidiMasterAudioProcessor& audioProcessor;

    juce::TextButton importButton { "Open .mid" }, soundFontButton { "SoundFont" },
                     exportInfillButton { "Exp Infill" }, exportFullButton { "Exp Full" },
                     generateButton { "Generate" },
                     addInstrumentButton { "+ Add" }, suggestButton { "Suggest" },
                     zoomOutButton { "-" }, zoomFitButton { "Fit" }, zoomInButton { "+" };
    TransportIconButton playButton { "Play", TransportIconButton::Icon::PlayPause },
                        stopButton { "Stop", TransportIconButton::Icon::Stop };
    DragMidiButton dragInfillButton { "Drag Infill" }, dragFullButton { "Drag Full" };
    juce::ComboBox variantCountBox;
    juce::ComboBox addInstrumentBox;
    juce::ComboBox deviceBox;
    juce::Label progressionLabel, arrangerLabel, creativityLabel, densityLabel, expressionLabel;
    juce::TextEditor progressionEditor;
    juce::Slider creativitySlider, densitySlider, expressionSlider;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> creativityAttachment,
                                                                          densityAttachment,
                                                                          expressionAttachment;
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
    bool gridScrubDragging = false;
    bool internalDragActive = false;
    bool generating = false;
    double generateStartMs = 0.0;
    double generateEstimatedMs = 0.0;
    double lastSecPerUnit = 0.0;
    double gridZoom = 1.0;
    double gridScrollX = 0.0;

    void syncLayerRows();
    void layoutLayerRows();
    void rebuildVariantButtons();
    void previewVariant (int index);

    void importMidi();
    void loadMidiFile (const juce::File& file);
    void exportMidi (bool infillOnly);
    void dragMidiOut (bool infillOnly);
    bool buildExportModel (bool infillOnly, midimaster::ArrangementModel& outModel, juce::String& error) const;
    double estimateGenerationSeconds() const noexcept;
    void refreshEstimateHint();
    void openSuggestMenu();
    void applyArrangerSuggestion (const juce::String& genreId, const juce::String& rhythmId,
                                  const juce::String& displayLabel);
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
    void seekAuditionToMs (double targetMs);
    void seekAuditionAtGridX (int mouseX);
    float getGridBarWidth (int viewportWidth) const noexcept;
    void setGridZoom (double newZoom, double anchorScreenX = -1.0);
    double currentPlayheadMs() const noexcept;
    double totalArrangementMs() const noexcept;
    void paintPlayhead (juce::Graphics&, int x0, int x1, int topY, int bottomY, float barWidth) const;
    void dispatchAuditionEvent (const AuditionEvent& event);
    void timerCallback() override;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (MidiMasterAudioProcessorEditor)
};
