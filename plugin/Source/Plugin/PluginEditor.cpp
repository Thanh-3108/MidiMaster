#include "Plugin/PluginEditor.h"
#include "Core/InstrumentCatalog.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <thread>

namespace
{
const auto background = juce::Colour (0xff0c0c0e);
const auto panel = juce::Colour (0xff121216);
const auto panelEdge = juce::Colour (0xff24242b);
const auto teal = juce::Colour (0xff34d399);
const auto amber = juce::Colour (0xfff59e0b);
const auto purple = juce::Colour (0xff818cf8);
const auto mutedText = juce::Colour (0xff71717a);

class T3LookAndFeel final : public juce::LookAndFeel_V4
{
public:
    void drawButtonBackground (juce::Graphics& g, juce::Button& button,
                               const juce::Colour& backgroundColour,
                               bool shouldDrawButtonAsHighlighted,
                               bool shouldDrawButtonAsDown) override
    {
        auto bounds = button.getLocalBounds().toFloat().reduced (0.5f);
        auto base = backgroundColour;
        if (! button.isEnabled())
            base = base.withMultipliedAlpha (0.45f);
        else if (shouldDrawButtonAsDown)
            base = base.brighter (0.22f);
        else if (shouldDrawButtonAsHighlighted)
            base = base.brighter (0.12f);

        g.setColour (base);
        g.fillRoundedRectangle (bounds, 7.0f);
        g.setColour (button.isEnabled() ? panelEdge.brighter (shouldDrawButtonAsHighlighted ? 0.25f : 0.05f)
                                        : panelEdge.withAlpha (0.4f));
        g.drawRoundedRectangle (bounds, 7.0f, 1.0f);
    }

    void drawComboBox (juce::Graphics& g, int width, int height, bool,
                       int, int, int, int, juce::ComboBox& box) override
    {
        auto bounds = juce::Rectangle<float> (0.5f, 0.5f,
                                              static_cast<float> (width) - 1.0f,
                                              static_cast<float> (height) - 1.0f);
        g.setColour (box.findColour (juce::ComboBox::backgroundColourId));
        g.fillRoundedRectangle (bounds, 7.0f);
        g.setColour (box.findColour (juce::ComboBox::outlineColourId));
        g.drawRoundedRectangle (bounds, 7.0f, 1.0f);

        const float ax = static_cast<float> (width) - 16.0f;
        const float ay = static_cast<float> (height) * 0.5f - 2.0f;
        juce::Path arrow;
        arrow.startNewSubPath (ax, ay);
        arrow.lineTo (ax + 4.5f, ay + 4.5f);
        arrow.lineTo (ax + 9.0f, ay);
        g.setColour (box.findColour (juce::ComboBox::arrowColourId));
        g.strokePath (arrow, juce::PathStrokeType (1.5f, juce::PathStrokeType::curved,
                                                    juce::PathStrokeType::rounded));
    }

    void drawLinearSlider (juce::Graphics& g, int x, int y, int width, int height,
                           float sliderPos, float, float,
                           juce::Slider::SliderStyle, juce::Slider& slider) override
    {
        const float trackY = static_cast<float> (y) + static_cast<float> (height) * 0.5f;
        const float trackLeft = static_cast<float> (x) + 4.0f;
        const float trackRight = static_cast<float> (x + width) - 4.0f;
        const float trackW = juce::jmax (1.0f, trackRight - trackLeft);

        g.setColour (juce::Colour (0xff27272e));
        g.fillRoundedRectangle (trackLeft, trackY - 1.5f, trackW, 3.0f, 1.5f);

        const float fillW = juce::jlimit (0.0f, trackW, sliderPos - trackLeft);
        const auto accent = slider.findColour (juce::Slider::thumbColourId);
        g.setColour (accent.withAlpha (0.85f));
        g.fillRoundedRectangle (trackLeft, trackY - 1.5f, fillW, 3.0f, 1.5f);

        const float thumbX = juce::jlimit (trackLeft, trackRight, sliderPos);
        g.setColour (juce::Colour (0xfff4f4f5));
        g.fillEllipse (thumbX - 5.0f, trackY - 5.0f, 10.0f, 10.0f);
        g.setColour (accent);
        g.drawEllipse (thumbX - 5.0f, trackY - 5.0f, 10.0f, 10.0f, 1.5f);
    }

    void drawTickBox (juce::Graphics& g, juce::Component& component,
                      float x, float y, float w, float h,
                      bool ticked, bool isEnabled, bool, bool) override
    {
        auto box = juce::Rectangle<float> (x, y, w, h).reduced (1.5f);
        g.setColour (ticked ? amber.withAlpha (0.22f) : juce::Colour (0xff18181d));
        g.fillRoundedRectangle (box, 4.0f);
        g.setColour (ticked ? amber : (isEnabled ? juce::Colour (0xff3f3f46) : juce::Colour (0xff27272a)));
        g.drawRoundedRectangle (box, 4.0f, 1.1f);
        if (ticked)
        {
            juce::Path tick;
            tick.startNewSubPath (box.getX() + box.getWidth() * 0.24f, box.getCentreY());
            tick.lineTo (box.getX() + box.getWidth() * 0.44f, box.getBottom() - box.getHeight() * 0.26f);
            tick.lineTo (box.getRight() - box.getWidth() * 0.22f, box.getY() + box.getHeight() * 0.26f);
            g.setColour (amber);
            g.strokePath (tick, juce::PathStrokeType (1.8f, juce::PathStrokeType::curved,
                                                       juce::PathStrokeType::rounded));
        }
        juce::ignoreUnused (component);
    }
};

void styleButton (juce::TextButton& button, juce::Colour colour)
{
    button.setColour (juce::TextButton::buttonColourId, colour.withAlpha (0.14f));
    button.setColour (juce::TextButton::buttonOnColourId, colour.withAlpha (0.28f));
    button.setColour (juce::TextButton::textColourOffId, juce::Colour (0xfff4f4f5));
    button.setColour (juce::TextButton::textColourOnId, juce::Colours::white);
}

void styleCombo (juce::ComboBox& box)
{
    box.setColour (juce::ComboBox::backgroundColourId, juce::Colour (0xff16161b));
    box.setColour (juce::ComboBox::outlineColourId, panelEdge);
    box.setColour (juce::ComboBox::textColourId, juce::Colour (0xfff4f4f5));
    box.setColour (juce::ComboBox::arrowColourId, juce::Colour (0xffa1a1aa));
}

juce::var postJson (const juce::String& baseUrl, const juce::String& path,
                    const juce::var& payload, int& status)
{
    auto url = juce::URL (baseUrl + path).withPOSTData (juce::JSON::toString (payload));
    auto options = juce::URL::InputStreamOptions (juce::URL::ParameterHandling::inPostData)
                       .withExtraHeaders ("Content-Type: application/json\r\n")
                       .withConnectionTimeoutMs (600000)
                       .withStatusCode (&status);
    auto stream = url.createInputStream (options);
    if (stream == nullptr)
        return {};
    return juce::JSON::parse (stream->readEntireStreamAsString());
}

juce::Colour stateColour (const juce::String& state)
{
    if (state == "LOCK")   return teal;
    if (state == "INFILL") return amber;
    return mutedText;
}

bool isTicked (const midimaster::TrackSlot& slot)
{
    return ! slot.isMuted() && slot.state != "LOCK";
}

void drawDashedVertical (juce::Graphics& g, float x, float top, float bottom,
                         juce::Colour colour, float dashLength = 5.0f, float gap = 4.0f)
{
    g.setColour (colour);
    for (float y = top; y < bottom; y += dashLength + gap)
        g.drawLine (x, y, x, juce::jmin (bottom, y + dashLength), 1.2f);
}

juce::String chordDisplayText (const juce::String& raw, const juce::String& normalized)
{
    auto clean = [] (const juce::String& value) -> juce::String
    {
        if (value.isEmpty() || value == "CHORD_NONE" || value == "NONE")
            return {};
        if (value.startsWith ("CHORD_"))
            return value.fromFirstOccurrenceOf ("CHORD_", false, false)
                        .replaceCharacter ('_', ' ');
        return value;
    };
    if (const auto r = clean (raw); r.isNotEmpty())
        return r;
    return clean (normalized);
}
} // namespace

MidiMasterAudioProcessorEditor::MidiMasterAudioProcessorEditor (MidiMasterAudioProcessor& p,
                                                               bool enableSidecarHealthPoll)
    : AudioProcessorEditor (&p), audioProcessor (p)
{
    t3LookAndFeel = std::make_unique<T3LookAndFeel>();
    setLookAndFeel (t3LookAndFeel.get());
    setSize (1120, 720);
    setResizable (false, false);
    setWantsKeyboardFocus (true);

    titleLabel.setText ("MidiMaster Standalone", juce::dontSendNotification);
    titleLabel.setFont (juce::FontOptions (16.0f, juce::Font::bold));
    titleLabel.setColour (juce::Label::textColourId, juce::Colour (0xfff8fafc));
    addAndMakeVisible (titleLabel);

    styleButton (importButton, teal);
    styleButton (soundFontButton, amber);
    styleButton (exportInfillButton, teal);
    styleButton (exportFullButton, purple);
    styleButton (dragInfillButton, amber);
    styleButton (dragFullButton, purple);
    styleButton (generateButton, amber);
    styleButton (addInstrumentButton, amber);

    importButton.setTooltip ("Open .mid file (Ctrl+O)");
    exportInfillButton.setTooltip ("Export only the generated infill tracks & selected bars as .mid (Ctrl+Shift+E)");
    exportFullButton.setTooltip ("Export the full arrangement with the selected version as .mid (Ctrl+E)");
    generateButton.setTooltip ("Generate ranked infill versions (Ctrl+G)");
    importButton.onClick = [this] { importMidi(); };
    soundFontButton.onClick = [this] { chooseSoundFont(); };
    exportInfillButton.onClick = [this] { exportMidi (true); };
    exportFullButton.onClick = [this] { exportMidi (false); };
    dragInfillButton.setTooltip ("Drag & drop the generated infill clip directly into your DAW or folder");
    dragFullButton.setTooltip ("Drag & drop the full arrangement directly into your DAW or folder");
    dragInfillButton.onDragOut = [this] { dragMidiOut (true); };
    dragFullButton.onDragOut = [this] { dragMidiOut (false); };
    dragInfillButton.onClick = [this]
    {
        updateStatus ("Drag this button straight into your DAW or folder (or click Exp Infill).", teal);
    };
    dragFullButton.onClick = [this]
    {
        updateStatus ("Drag this button straight into your DAW or folder (or click Exp Full).", purple);
    };
    generateButton.onClick = [this] { generateMidi(); };
    playButton.setTooltip ("Play / pause preview (Space)");
    stopButton.setTooltip ("Stop and return to start (Esc / Home)");
    playButton.onClick = [this]
    {
        if (auditioning)
        {
            auditionPausedMs = juce::Time::getMillisecondCounterHiRes() - auditionStartMs;
            stopAudition();
        }
        else
        {
            startAudition();
        }
    };
    stopButton.onClick = [this]
    {
        auditionPausedMs = 0.0;
        auditionCursor = 0;
        stopAudition();
    };
    addInstrumentButton.onClick = [this] { addSelectedInstrument(); };

    variantCountBox.addItem ("1 version", 1);
    for (int count = 2; count <= 6; ++count)
        variantCountBox.addItem (juce::String (count) + " versions", count);
    variantCountBox.setSelectedId (3, juce::dontSendNotification);
    variantCountBox.setTooltip ("Choose how many ranked versions to generate (1-6)");
    variantCountBox.onChange = [this] { refreshEstimateHint(); };
    styleCombo (variantCountBox);
    addAndMakeVisible (variantCountBox);

    for (juce::TextButton* button : { &importButton, &soundFontButton, &exportInfillButton, &exportFullButton,
                                      static_cast<juce::TextButton*> (&dragInfillButton),
                                      static_cast<juce::TextButton*> (&dragFullButton),
                                      &generateButton, &addInstrumentButton,
                                      &suggestButton, &zoomOutButton, &zoomFitButton, &zoomInButton })
        addAndMakeVisible (*button);
    addAndMakeVisible (playButton);
    addAndMakeVisible (stopButton);

    arrangerLabel.setText ("ARRANGER", juce::dontSendNotification);
    arrangerLabel.setColour (juce::Label::textColourId, juce::Colour (0xffcbd5e1));
    arrangerLabel.setFont (juce::FontOptions (9.5f, juce::Font::bold));
    addAndMakeVisible (arrangerLabel);
    styleButton (suggestButton, amber);
    suggestButton.setTooltip ("Choose Genre + Rhythm to analyze song, span, and locked/target tracks and suggest Creativity, Density, Expression & counterpoint guidance");
    suggestButton.onClick = [this] { openSuggestMenu(); };

    for (auto* button : { &zoomOutButton, &zoomFitButton, &zoomInButton })
        styleButton (*button, teal);
    zoomOutButton.setTooltip ("Zoom out piano roll grid");
    zoomFitButton.setTooltip ("Reset grid zoom to fit entire song");
    zoomInButton.setTooltip ("Zoom in piano roll grid (or Ctrl+Wheel)");
    zoomOutButton.onClick = [this] { setGridZoom (gridZoom / 1.45); };
    zoomFitButton.onClick = [this] { setGridZoom (1.0); };
    zoomInButton.onClick = [this] { setGridZoom (gridZoom * 1.45); };

    auto configureParamSlider = [this] (juce::Label& label, juce::Slider& slider,
                                          const juce::String& title, const juce::String& tooltip,
                                          juce::Colour accent)
    {
        label.setText (title, juce::dontSendNotification);
        label.setColour (juce::Label::textColourId, juce::Colour (0xffcbd5e1));
        label.setFont (juce::FontOptions (9.5f, juce::Font::bold));
        addAndMakeVisible (label);

        slider.setSliderStyle (juce::Slider::LinearHorizontal);
        slider.setTextBoxStyle (juce::Slider::TextBoxRight, false, 34, 18);
        slider.setColour (juce::Slider::thumbColourId, accent);
        slider.setColour (juce::Slider::trackColourId, accent.withAlpha (0.65f));
        slider.setColour (juce::Slider::backgroundColourId, juce::Colour (0xff16161b));
        slider.setColour (juce::Slider::textBoxTextColourId, juce::Colour (0xffe2e8f0));
        slider.setColour (juce::Slider::textBoxOutlineColourId, juce::Colours::transparentBlack);
        slider.setTooltip (tooltip);
        addAndMakeVisible (slider);
    };
    configureParamSlider (creativityLabel, creativitySlider, "CREATIVITY",
                          "Sampling temperature / melodic freedom (0 = conservative, 1 = adventurous)", amber);
    configureParamSlider (densityLabel, densitySlider, "DENSITY",
                          "Target note density bias (0 = sparser, 1 = busier)", teal);
    configureParamSlider (expressionLabel, expressionSlider, "EXPRESSION",
                          "Velocity & expression depth (0 = flat, 1 = expressive)", purple);

    auto& apvts = audioProcessor.getAPVTS();
    creativityAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment> (
        apvts, "creativity", creativitySlider);
    densityAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment> (
        apvts, "noteDensity", densitySlider);
    expressionAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment> (
        apvts, "expressionDepth", expressionSlider);

    for (auto& button : variantButtons)
    {
        styleButton (button, amber);
        button.setVisible (false);
        addAndMakeVisible (button);
    }
    for (int i = 0; i < 6; ++i)
    {
        variantButtons[i].onClick = [this, i]
        {
            if (i < static_cast<int> (variants.size()))
                previewVariant (i);
        };
    }

    for (int id = 0; id < midimaster::kNumInstruments; ++id)
        addInstrumentBox.addItem (juce::String (id) + " | " + midimaster::instrumentName (id), id + 1);
    addInstrumentBox.setSelectedId (130, juce::dontSendNotification);
    styleCombo (addInstrumentBox);
    addAndMakeVisible (addInstrumentBox);

    progressionLabel.setText ("CHORDS (one per selected bar)", juce::dontSendNotification);
    progressionLabel.setColour (juce::Label::textColourId, juce::Colour (0xffcbd5e1));
    progressionLabel.setFont (juce::FontOptions (10.0f, juce::Font::bold));
    addAndMakeVisible (progressionLabel);
    progressionEditor.setTextToShowWhenEmpty ("Optional: C#m F#m | blank = infer from locked tracks",
                                               juce::Colour (0xff64748b));
    progressionEditor.setColour (juce::TextEditor::backgroundColourId, juce::Colour (0xff16161b));
    progressionEditor.setColour (juce::TextEditor::textColourId, juce::Colour (0xffe2e8f0));
    progressionEditor.setColour (juce::TextEditor::outlineColourId, panelEdge);
    progressionEditor.setColour (juce::TextEditor::focusedOutlineColourId, teal);
    progressionEditor.setTooltip ("Optional manual chord progression. Enter exactly one chord per selected bar, e.g. C#m F#m. Leave blank to use confidence-gated harmony from locked tracks.");
    addAndMakeVisible (progressionEditor);

    deviceBox.addItem ("Auto", 1);
    deviceBox.addItem ("CPU", 2);
    deviceBox.addItem ("GPU (CUDA)", 3);
    deviceBox.addItem ("GPU (DirectML)", 4);
    deviceBox.setItemEnabled (3, false);
    deviceBox.setItemEnabled (4, false);
    deviceBox.setSelectedId (1, juce::dontSendNotification);
    deviceBox.setTooltip ("Inference device for the local sidecar. GPU reloads the model.");
    styleCombo (deviceBox);
    deviceBox.onChange = [this] { changeInferenceDevice(); };
    addAndMakeVisible (deviceBox);

    tracksLabel.setText ("INSTRUMENTS | tick to (re)generate in selected bars", juce::dontSendNotification);
    tracksLabel.setColour (juce::Label::textColourId, juce::Colour (0xffcbd5e1));
    tracksLabel.setFont (juce::FontOptions (11.0f, juce::Font::bold));
    addAndMakeVisible (tracksLabel);

    variantHintLabel.setText ("1) Drag bars  2) Tick instruments  3) Generate  4) Play  5) Accept  6) Export",
                              juce::dontSendNotification);
    variantHintLabel.setColour (juce::Label::textColourId, juce::Colour (0xff94a3b8));
    variantHintLabel.setFont (juce::FontOptions (10.0f));
    addAndMakeVisible (variantHintLabel);

    statusLabel.setColour (juce::Label::textColourId, juce::Colour (0xff94a3b8));
    statusLabel.setFont (juce::FontOptions (10.5f));
    addAndMakeVisible (statusLabel);

    refreshFromModel();
    applySoundFontStatus();
    updateStatus (audioProcessor.isGmSoundFontLoaded()
                      ? "GM SoundFont ready | " + audioProcessor.getSoundFontName()
                      : "Using preview SF2 | click SoundFont to load a full GM .sf2",
                  audioProcessor.isGmSoundFontLoaded() ? teal : amber);

    if (enableSidecarHealthPoll)
    {
        const auto healthUrl = model().sidecarUrl + "/health";
        juce::Component::SafePointer<MidiMasterAudioProcessorEditor> safeThis (this);
        std::thread ([safeThis, healthUrl]
        {
            juce::String response;
            auto stream = juce::URL (healthUrl).createInputStream (
                juce::URL::InputStreamOptions (juce::URL::ParameterHandling::inAddress).withConnectionTimeoutMs (1500));
            if (stream != nullptr)
                response = stream->readEntireStreamAsString();
            const bool ok = response.contains ("\"status\":\"ok\"") || response.contains ("\"status\": \"ok\"");
            juce::String backend { "Local Sidecar" };
            const auto parsed = juce::JSON::parse (response);
            if (auto* object = parsed.getDynamicObject())
            {
                auto device = object->getProperty ("device_backend").toString();
                if (device.isEmpty())
                    device = object->getProperty ("device").toString();
                if (device == "privateuseone")
                    device = "dml";
                if (device.isNotEmpty())
                    backend = "Sidecar (" + device.toUpperCase() + ")";
            }
            juce::MessageManager::callAsync ([safeThis, ok, backend, parsed]
            {
                if (safeThis != nullptr)
                    safeThis->applySidecarHealth (parsed, ok, backend);
            });
        }).detach();
    }
}

MidiMasterAudioProcessorEditor::~MidiMasterAudioProcessorEditor()
{
    stopAudition();
    setLookAndFeel (nullptr);
    if (previewActive)
        model().getSlots() = exportSlots;
}

void MidiMasterAudioProcessorEditor::refreshFromModel()
{
    applySoundFontStatus();

    if (generating)
    {
        const double elapsedSec = juce::jmax (0.0, (juce::Time::getMillisecondCounterHiRes() - generateStartMs) / 1000.0);
        const double estSec = juce::jmax (1.0, generateEstimatedMs / 1000.0);
        const double remSec = juce::jmax (0.0, estSec - elapsedSec);
        variantHintLabel.setText ("Generating... " + juce::String (juce::roundToInt (elapsedSec)) + "s elapsed"
                                      + (remSec > 0.5 ? "  |  ~" + juce::String (juce::roundToInt (remSec)) + "s left"
                                                      : "  |  finishing up..."),
                                  juce::dontSendNotification);
    }
    else
    {
        refreshEstimateHint();
    }

    syncLayerRows();
    layoutLayerRows();
    rebuildVariantButtons();
    repaint();
}

double MidiMasterAudioProcessorEditor::estimateGenerationSeconds() const noexcept
{
    int ticked = 0;
    for (const auto& slot : model().getSlots())
        if (isTicked (slot))
            ++ticked;
    const int nTargets = juce::jmax (1, ticked);
    const int nBars = juce::jmax (1, model().getMaskEnd() - model().getMaskStart() + 1);
    const int nVariants = juce::jlimit (1, 6, variantCountBox.getSelectedId() > 0 ? variantCountBox.getSelectedId() : 3);
    const double units = static_cast<double> (nTargets * nBars * nVariants);

    double secPerUnit = lastSecPerUnit;
    if (secPerUnit <= 0.0)
    {
        const auto dev = deviceBox.getText().toLowerCase();
        if (dev.contains ("cuda"))
            secPerUnit = 0.25;
        else if (dev.contains ("directml"))
            secPerUnit = 1.65;
        else
            secPerUnit = 0.85;
    }
    return 1.2 + units * secPerUnit;
}

void MidiMasterAudioProcessorEditor::refreshEstimateHint()
{
    if (generating)
        return;

    const int ticked = static_cast<int> (std::count_if (model().getSlots().begin(),
                                                       model().getSlots().end(),
                                                       [] (const auto& slot) { return isTicked (slot); }));
    const int nBars = juce::jmax (1, model().getMaskEnd() - model().getMaskStart() + 1);
    const int nVariants = juce::jlimit (1, 6, variantCountBox.getSelectedId() > 0 ? variantCountBox.getSelectedId() : 3);
    const int estSec = juce::jmax (1, juce::roundToInt (estimateGenerationSeconds()));

    if (variants.empty())
    {
        variantHintLabel.setText (ticked > 0
                                      ? "Est. ~" + juce::String (estSec) + "s (" + juce::String (ticked)
                                            + " track x " + juce::String (nBars) + " bar x "
                                            + juce::String (nVariants) + " ver)  |  Click Generate"
                                      : "1) Drag bars  2) Tick instruments  3) Generate (~" + juce::String (estSec)
                                            + "s)  4) Click version  5) Drag or Export .mid",
                                  juce::dontSendNotification);
    }
    else
    {
        variantHintLabel.setText ("Click a version to audition, then Drag or Export (Infill / Full)  |  Next gen ~"
                                      + juce::String (estSec) + "s",
                                  juce::dontSendNotification);
    }
}

void MidiMasterAudioProcessorEditor::syncLayerRows()
{
    const auto& slots = model().getSlots();
    const size_t maxVisible = 16;
    const size_t targetCount = juce::jmin (maxVisible, slots.size());

    while (layerRows.size() > targetCount)
        layerRows.pop_back();

    while (layerRows.size() < targetCount)
    {
        auto row = std::make_unique<LayerRow>();
        row->tick.setColour (juce::ToggleButton::textColourId, juce::Colour (0xffe2e8f0));
        row->tick.setColour (juce::ToggleButton::tickColourId, amber);
        row->tick.setColour (juce::ToggleButton::tickDisabledColourId, mutedText);
        addAndMakeVisible (row->tick);
        row->tick.onClick = [this, raw = row.get()]
        {
            const int sIdx = raw->slotIdx;
            const bool on = raw->tick.getToggleState();
            model().setSlotState (sIdx, on ? "INFILL" : "LOCK");
            if (previewActive)
                for (auto& slot : exportSlots)
                    if (slot.slotIdx == sIdx)
                        slot.state = on ? "INFILL" : "LOCK";
            ++generationRevision;
            model().activeSlot = sIdx;
            model().setMode (on ? "FIM Infill" : "New Arrangement");
            refreshFromModel();
        };
        layerRows.push_back (std::move (row));
    }

    for (size_t i = 0; i < targetCount; ++i)
    {
        const auto& slot = slots[i];
        auto& row = *layerRows[i];
        row.slotIdx = slot.slotIdx;
        const bool active = isTicked (slot);
        row.tick.setToggleState (active, juce::dontSendNotification);
        row.tick.setButtonText (juce::String (slot.instId) + " | " + slot.label
                                + "  (" + juce::String (slot.noteCount()) + "n)");
        row.tick.setColour (juce::ToggleButton::textColourId,
                            slot.isMuted() ? mutedText : (active ? juce::Colour (0xfffbbf24)
                                                                 : juce::Colour (0xffe2e8f0)));
    }
}

void MidiMasterAudioProcessorEditor::layoutLayerRows()
{
    const auto area = matrixBounds();
    const int top = area.getY() + 72;
    const int available = area.getBottom() - 12 - top;
    const int count = static_cast<int> (layerRows.size());
    const int rowHeight = count <= 0 ? 25 : juce::jlimit (22, 27, available / count);

    for (int i = 0; i < count; ++i)
    {
        const int y = top + i * rowHeight;
        layerRows[static_cast<size_t> (i)]->tick.setBounds (14, y, trackHeaderWidth() - 26, rowHeight - 2);
    }
}

void MidiMasterAudioProcessorEditor::rebuildVariantButtons()
{
    for (int i = 0; i < 6; ++i)
    {
        auto& button = variantButtons[i];
        if (i < static_cast<int> (variants.size()))
        {
            const auto& variant = variants[static_cast<size_t> (i)];
            button.setVisible (true);
            button.setButtonText (juce::String (i + 1) + " | " + juce::String (variant.score, 2));
            styleButton (button, i == selectedVariant ? teal : amber);
            button.setToggleState (i == selectedVariant, juce::dontSendNotification);
        }
        else
        {
            button.setVisible (false);
        }
    }
    generateButton.setButtonText (variants.empty() ? "Generate" : "Generate again");
}

void MidiMasterAudioProcessorEditor::updateStatus (const juce::String& text, juce::Colour colour)
{
    statusLabel.setText (text, juce::dontSendNotification);
    statusLabel.setColour (juce::Label::textColourId, colour);
}

void MidiMasterAudioProcessorEditor::applySoundFontStatus()
{
    auto& arrangement = model();
    arrangement.soundFontReady = audioProcessor.isSf2EngineReady();
    arrangement.soundFontIsGm = audioProcessor.isGmSoundFontLoaded();
    arrangement.soundFontName = audioProcessor.getSoundFontName();
    const auto prefix = arrangement.soundFontIsGm ? "GM: " : "SF2: ";
    soundFontButton.setButtonText (prefix + arrangement.soundFontName + " | change");
    soundFontButton.setTooltip (prefix + arrangement.soundFontName + " | click to choose another .sf2");
    styleButton (soundFontButton, arrangement.soundFontIsGm ? teal : amber);
}

void MidiMasterAudioProcessorEditor::selectDeviceBoxItem (const juce::String& device)
{
    const int itemId = device == "cpu" ? 2 : (device == "cuda" ? 3 : (device == "dml" ? 4 : 1));
    if (deviceBox.getSelectedId() == itemId)
        return;
    suppressDeviceSelection = true;
    deviceBox.setSelectedId (itemId, juce::dontSendNotification);
    suppressDeviceSelection = false;
}

void MidiMasterAudioProcessorEditor::applySidecarHealth (const juce::var& payload, bool ok,
                                                         const juce::String& backend)
{
    auto& arrangement = model();
    arrangement.sidecarConnected = ok;
    arrangement.sidecarBackend = ok ? backend : "offline";
    arrangement.sidecarStatusText = ok ? backend : "Sidecar offline";

    juce::String activeName;
    if (auto* object = payload.getDynamicObject())
    {
        sidecarCheckpointPath = object->getProperty ("checkpoint_path").toString();
        sidecarProfile = object->getProperty ("profile").toString();
        sidecarIsFallback = static_cast<bool> (object->getProperty ("is_fallback"));
        const auto requested = object->getProperty ("requested_device").toString();
        sidecarRequestedDevice = requested.isNotEmpty() ? requested : "auto";
        activeName = object->getProperty ("device_name").toString();

        if (auto* devices = object->getProperty ("devices").getArray())
        {
            for (const auto& entry : *devices)
            {
                const auto id = entry.getProperty ("id", {}).toString();
                const bool available = static_cast<bool> (entry.getProperty ("available", false));
                if (id == "cuda")
                    sidecarCudaAvailable = available;
                else if (id == "dml")
                    sidecarDmlAvailable = available;
            }
        }

        deviceBox.setItemEnabled (3, sidecarCudaAvailable);
        deviceBox.setItemEnabled (4, sidecarDmlAvailable);
        selectDeviceBoxItem (sidecarRequestedDevice);
    }

    if (! ok)
        updateStatus ("Sidecar offline | run: python -m sidecar", amber);
    else if (activeName.isNotEmpty())
        updateStatus (backend + " | " + activeName + " | Open .mid, drag bars, tick instruments", teal);
    else
        updateStatus (backend + " | Open .mid, drag bars, tick instruments", teal);

    refreshFromModel();
}

void MidiMasterAudioProcessorEditor::changeInferenceDevice()
{
    if (suppressDeviceSelection)
        return;

    const int itemId = deviceBox.getSelectedId();
    const juce::String target = itemId == 2 ? "cpu"
                              : itemId == 3 ? "cuda"
                              : itemId == 4 ? "dml"
                                            : "auto";
    if (target == sidecarRequestedDevice)
        return;

    if ((target == "cuda" && ! sidecarCudaAvailable)
        || (target == "dml" && ! sidecarDmlAvailable))
    {
        updateStatus (deviceBox.getText() + " is not available in this build | using "
                          + sidecarRequestedDevice,
                      amber);
        selectDeviceBoxItem (sidecarRequestedDevice);
        return;
    }

    if (! generateButton.isEnabled())
    {
        updateStatus ("Wait for the current generation to finish before switching device.", amber);
        selectDeviceBoxItem (sidecarRequestedDevice);
        return;
    }

    auto* object = new juce::DynamicObject();
    const bool fallback = sidecarIsFallback || sidecarCheckpointPath.isEmpty();
    object->setProperty ("fallback", fallback);
    if (fallback)
        object->setProperty ("profile", sidecarProfile.isNotEmpty() ? sidecarProfile : juce::String ("tiny"));
    else
        object->setProperty ("ckpt_dir", sidecarCheckpointPath);
    object->setProperty ("device", target);
    const juce::var payload (object);
    const auto url = model().sidecarUrl;
    const auto label = deviceBox.getText();

    deviceBox.setEnabled (false);
    updateStatus ("Switching inference to " + label + " | reloading model...", amber);

    juce::Component::SafePointer<MidiMasterAudioProcessorEditor> safeThis (this);
    std::thread ([safeThis, url, payload, target, label]
    {
        int httpStatus = 0;
        const auto result = postJson (url, "/models/load", payload, httpStatus);
        const bool ok = httpStatus >= 200 && httpStatus < 300;
        juce::String error;
        if (! ok)
        {
            error = result.getProperty ("detail", {}).toString();
            if (error.isEmpty())
                error = httpStatus == 0 ? "Sidecar offline | run: python -m sidecar"
                                        : "HTTP " + juce::String (httpStatus);
        }
        const auto activeName = result.getProperty ("device_name", {}).toString();

        juce::MessageManager::callAsync ([safeThis, ok, target, label, activeName, error]
        {
            if (safeThis == nullptr)
                return;
            safeThis->deviceBox.setEnabled (true);
            if (ok)
            {
                safeThis->sidecarRequestedDevice = target;
                safeThis->updateStatus ("Inference device: " + label
                                            + (activeName.isNotEmpty() ? " | " + activeName : ""),
                                        teal);
                safeThis->refreshFromModel();
            }
            else
            {
                safeThis->updateStatus ("Device switch failed: " + error, amber);
                safeThis->selectDeviceBoxItem (safeThis->sidecarRequestedDevice);
            }
        });
    }).detach();
}

void MidiMasterAudioProcessorEditor::loadMidiFile (const juce::File& file)
{
    if (! file.existsAsFile())
        return;

    sourceMidi = file;
    juce::String error;
    if (model().importMidiFile (sourceMidi, error))
    {
        ++generationRevision;
        variants.clear();
        selectedVariant = -1;
        acceptedVariant = -1;
        exportSlots.clear();
        previewActive = false;
        model().arrangerGuidance = {};
        gridZoom = 1.0;
        gridScrollX = 0.0;
        const int maxMask = juce::jmax (0, juce::jmin (7, model().totalBars - 1));
        model().setMaskSpan (0, maxMask);
        model().activeSlot = 0;
        updateStatus ("Opened " + sourceMidi.getFileName()
                          + " | drag bars 1-" + juce::String (maxMask + 1)
                          + " on the ruler, then tick instruments",
                      teal);
    }
    else
    {
        updateStatus (error, amber);
    }
    refreshFromModel();
}

bool MidiMasterAudioProcessorEditor::isInterestedInFileDrag (const juce::StringArray& files)
{
    if (internalDragActive)
        return false;
    const auto dragTempDir = juce::File::getSpecialLocation (juce::File::tempDirectory)
                                 .getChildFile ("MidiMasterDrag")
                                 .getFullPathName();
    for (const auto& path : files)
    {
        if (path.startsWithIgnoreCase (dragTempDir))
            continue;
        if (path.endsWithIgnoreCase (".mid") || path.endsWithIgnoreCase (".midi"))
            return true;
    }
    return false;
}

void MidiMasterAudioProcessorEditor::filesDropped (const juce::StringArray& files, int, int)
{
    if (internalDragActive)
        return;
    const auto dragTempDir = juce::File::getSpecialLocation (juce::File::tempDirectory)
                                 .getChildFile ("MidiMasterDrag")
                                 .getFullPathName();
    for (const auto& path : files)
    {
        if (path.startsWithIgnoreCase (dragTempDir))
            continue;
        if (path.endsWithIgnoreCase (".mid") || path.endsWithIgnoreCase (".midi"))
        {
            loadMidiFile (juce::File (path));
            break;
        }
    }
}

void MidiMasterAudioProcessorEditor::importMidi()
{
    fileChooser = std::make_unique<juce::FileChooser> ("Open a MIDI arrangement", juce::File {}, "*.mid;*.midi");
    juce::Component::SafePointer<MidiMasterAudioProcessorEditor> safeThis (this);
    fileChooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                              [safeThis] (const juce::FileChooser& chooser)
    {
        if (safeThis == nullptr)
            return;
        if (chooser.getResult().existsAsFile())
            safeThis->loadMidiFile (chooser.getResult());
        safeThis->fileChooser.reset();
    });
}

bool MidiMasterAudioProcessorEditor::buildExportModel (bool infillOnly, midimaster::ArrangementModel& outModel,
                                                       juce::String& error) const
{
    outModel = model();
    if (! infillOnly)
        return true;

    const int barTicks = juce::jmax (1, outModel.getBarTicks());
    const int maskStartBar = juce::jlimit (0, juce::jmax (0, outModel.totalBars - 1), outModel.getMaskStart());
    const int maskEndBar = juce::jlimit (maskStartBar, juce::jmax (maskStartBar, outModel.totalBars - 1),
                                         outModel.getMaskEnd());
    const int spanStartTick = maskStartBar * barTicks;
    const int spanEndTick = (maskEndBar + 1) * barTicks;

    std::vector<midimaster::TrackSlot> filtered;
    int totalNotes = 0;
    for (const auto& slot : outModel.getSlots())
    {
        if (! isTicked (slot))
            continue;
        midimaster::TrackSlot copySlot = slot;
        copySlot.notes.clear();
        copySlot.pitchBends.clear();
        copySlot.sustains.clear();
        for (const auto& note : slot.notes)
        {
            if (note.startTicks >= spanStartTick && note.startTicks < spanEndTick)
            {
                auto n = note;
                n.startTicks -= spanStartTick;
                n.durTicks = juce::jmin (n.durTicks, spanEndTick - note.startTicks);
                copySlot.notes.push_back (n);
                ++totalNotes;
            }
        }
        for (const auto& bend : slot.pitchBends)
        {
            if (bend.timeTicks >= spanStartTick && bend.timeTicks < spanEndTick)
            {
                auto b = bend;
                b.timeTicks -= spanStartTick;
                copySlot.pitchBends.push_back (b);
            }
        }
        for (const auto& sus : slot.sustains)
        {
            if (sus.timeTicks >= spanStartTick && sus.timeTicks < spanEndTick)
            {
                auto s = sus;
                s.timeTicks -= spanStartTick;
                copySlot.sustains.push_back (s);
            }
        }
        filtered.push_back (std::move (copySlot));
    }

    if (filtered.empty() || totalNotes == 0)
    {
        error = "No ticked infill notes in bars " + juce::String (maskStartBar + 1)
                + "-" + juce::String (maskEndBar + 1) + " to export.";
        return false;
    }

    outModel.getSlots() = std::move (filtered);
    outModel.totalBars = maskEndBar - maskStartBar + 1;
    outModel.setMaskSpan (0, outModel.totalBars - 1);
    return true;
}

void MidiMasterAudioProcessorEditor::exportMidi (bool infillOnly)
{
    midimaster::ArrangementModel testModel;
    juce::String prepError;
    if (! buildExportModel (infillOnly, testModel, prepError))
    {
        updateStatus (prepError, amber);
        return;
    }

    const int barStart = model().getMaskStart() + 1;
    const int barEnd = model().getMaskEnd() + 1;
    const juce::String defaultName = infillOnly
        ? ("MidiMaster_Infill_bars" + juce::String (barStart) + "-" + juce::String (barEnd) + ".mid")
        : "MidiMaster_Full.mid";

    fileChooser = std::make_unique<juce::FileChooser> (
        infillOnly ? "Export Infill MIDI clip" : "Export Full MIDI arrangement",
        juce::File::getSpecialLocation (juce::File::userDesktopDirectory).getChildFile (defaultName),
        "*.mid");
    juce::Component::SafePointer<MidiMasterAudioProcessorEditor> safeThis (this);
    fileChooser->launchAsync (juce::FileBrowserComponent::saveMode | juce::FileBrowserComponent::canSelectFiles,
                              [safeThis, infillOnly] (const juce::FileChooser& chooser)
    {
        if (safeThis == nullptr)
            return;
        auto target = chooser.getResult();
        if (target != juce::File {})
        {
            if (! target.hasFileExtension (".mid"))
                target = target.withFileExtension (".mid");
            juce::String error;
            midimaster::ArrangementModel exportModel;
            if (safeThis->buildExportModel (infillOnly, exportModel, error)
                && exportModel.exportMidiFile (target, false, error))
            {
                safeThis->updateStatus ("Exported " + target.getFileName()
                                            + (infillOnly ? " (infill only)" : " (full arrangement)"),
                                        teal);
            }
            else
            {
                safeThis->updateStatus (error, amber);
            }
        }
        safeThis->fileChooser.reset();
    });
}

void MidiMasterAudioProcessorEditor::dragMidiOut (bool infillOnly)
{
    midimaster::ArrangementModel exportModel;
    juce::String error;
    if (! buildExportModel (infillOnly, exportModel, error))
    {
        updateStatus (error, amber);
        return;
    }

    auto tempDir = juce::File::getSpecialLocation (juce::File::tempDirectory).getChildFile ("MidiMasterDrag");
    tempDir.createDirectory();
    const int barStart = model().getMaskStart() + 1;
    const int barEnd = model().getMaskEnd() + 1;
    const juce::String fileName = infillOnly
        ? ("MidiMaster_Infill_bars" + juce::String (barStart) + "-" + juce::String (barEnd) + ".mid")
        : "MidiMaster_Full.mid";
    auto tempFile = tempDir.getChildFile (fileName);
    if (! exportModel.exportMidiFile (tempFile, false, error))
    {
        updateStatus (error, amber);
        return;
    }

    updateStatus ("Dragging " + fileName + " -> drop into your DAW or folder", teal);
    internalDragActive = true;
    juce::DragAndDropContainer::performExternalDragDropOfFiles ({ tempFile.getFullPathName() }, false, this);
    internalDragActive = false;
}

void MidiMasterAudioProcessorEditor::addSelectedInstrument()
{
    const int instrumentId = addInstrumentBox.getSelectedId() - 1;
    const int slotIdx = model().addInstrumentSlot (instrumentId);
    if (slotIdx < 0)
    {
        updateStatus (model().lastWarning.isNotEmpty() ? model().lastWarning
                                                       : "Could not add instrument",
                      amber);
        return;
    }
    if (previewActive)
        if (const auto* added = model().findSlot (slotIdx))
            exportSlots.push_back (*added);
    ++generationRevision;
    model().setMode ("FIM Infill");
    updateStatus ("Added " + midimaster::instrumentName (instrumentId) + " ("
                      + juce::String (instrumentId) + ") | ticked for generation",
                  teal);
    refreshFromModel();
}

void MidiMasterAudioProcessorEditor::chooseSoundFont()
{
    fileChooser = std::make_unique<juce::FileChooser> ("Choose a General MIDI SoundFont", juce::File {}, "*.sf2");
    juce::Component::SafePointer<MidiMasterAudioProcessorEditor> safeThis (this);
    fileChooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                              [safeThis] (const juce::FileChooser& chooser)
    {
        if (safeThis == nullptr)
            return;
        const auto file = chooser.getResult();
        if (file.existsAsFile())
        {
            if (safeThis->audioProcessor.loadSoundFontFromFile (file))
            {
                safeThis->model().soundFontPath = file.getFullPathName();
                safeThis->applySoundFontStatus();
                safeThis->updateStatus ("Loaded SoundFont " + file.getFileName() + " ("
                                            + juce::String (safeThis->audioProcessor.getSoundFontPresetCount())
                                            + " presets) | audition uses real GM voices",
                                        teal);
            }
            else
            {
                safeThis->updateStatus ("Could not load " + file.getFileName()
                                            + " | falling back to bundled preview",
                                        amber);
            }
            safeThis->refreshFromModel();
        }
        safeThis->fileChooser.reset();
    });
}

void MidiMasterAudioProcessorEditor::openSuggestMenu()
{
    struct GenreDef { const char* id; const char* label; };
    struct RhythmDef { const char* id; const char* label; };

    const GenreDef genres[] = {
        { "bolero",    "Bolero / Rumba" },
        { "ballad",    "Pop / Ballad" },
        { "folk",      "Vietnamese Folk" },
        { "cinematic", "Cinematic / Orchestral" },
        { "jazz",      "Jazz / Bossa" },
        { "lofi",      "Lo-fi / Chill" }
    };
    const RhythmDef rhythms[] = {
        { "breathing",  "Breathing / Counterpoint (leave space for lead)" },
        { "steady",     "Steady Groove (on-beat anchor)" },
        { "syncopated", "Syncopated / Arpeggio (off-beat movement)" },
        { "dense",      "Lush / Dense (fuller backing)" }
    };

    juce::PopupMenu menu;
    int itemId = 1;
    std::vector<std::tuple<int, juce::String, juce::String, juce::String>> actions;

    for (const auto& g : genres)
    {
        juce::PopupMenu sub;
        for (const auto& r : rhythms)
        {
            sub.addItem (itemId, r.label);
            actions.emplace_back (itemId, juce::String (g.id), juce::String (r.id),
                                  juce::String (g.label) + " · " + juce::String (r.label).upToFirstOccurrenceOf (" (", false, false));
            ++itemId;
        }
        menu.addSubMenu (g.label, sub);
    }

    juce::Component::SafePointer<MidiMasterAudioProcessorEditor> safeThis (this);
    menu.showMenuAsync (juce::PopupMenu::Options().withTargetComponent (&suggestButton),
                        [safeThis, actions] (int chosenId)
    {
        if (safeThis == nullptr || chosenId <= 0)
            return;
        for (const auto& [id, gId, rId, label] : actions)
        {
            if (id == chosenId)
            {
                safeThis->applyArrangerSuggestion (gId, rId, label);
                break;
            }
        }
    });
}

void MidiMasterAudioProcessorEditor::applyArrangerSuggestion (const juce::String& genreId,
                                                              const juce::String& rhythmId,
                                                              const juce::String& displayLabel)
{
    const auto& arrangement = model();
    const int barCount = juce::jmax (1, arrangement.totalBars);
    const int barTicks = juce::jmax (1, arrangement.getBarTicks());
    const int maskStartBar = juce::jlimit (0, barCount - 1, arrangement.getMaskStart());
    const int maskEndBar = juce::jlimit (maskStartBar, barCount - 1, arrangement.getMaskEnd());
    const int spanBars = juce::jmax (1, maskEndBar - maskStartBar + 1);
    const int spanStartTick = maskStartBar * barTicks;
    const int spanEndTick = (maskEndBar + 1) * barTicks;

    // 1) Overall song density (non-drum notes/bar)
    int songNotes = 0;
    int lockedSpanNotes = 0;
    int leadSpanNotes = 0;
    int nTargets = 0;
    int nLocked = 0;
    int targetAnchorOnly = 0;
    std::vector<int> leadPitches;

    for (const auto& slot : arrangement.getSlots())
    {
        if (slot.isMuted())
            continue;
        if (! slot.isDrum)
            songNotes += static_cast<int> (slot.notes.size());

        const bool ticked = isTicked (slot);
        if (ticked)
        {
            ++nTargets;
            if (slot.roleId == 2 || slot.roleId == 5) // HARMONY_PAD or BASS
                ++targetAnchorOnly;
            continue;
        }

        ++nLocked;
        if (slot.isDrum)
            continue;

        const bool isLeadRole = (slot.roleId == 0 || slot.roleId == 1); // MELODY_LEAD or COUNTER_ARP
        for (const auto& note : slot.notes)
        {
            if (note.startTicks >= spanStartTick && note.startTicks < spanEndTick)
            {
                ++lockedSpanNotes;
                if (isLeadRole)
                {
                    ++leadSpanNotes;
                    leadPitches.push_back (note.pitch);
                }
            }
        }
    }

    const double songNotesPerBar = static_cast<double> (songNotes) / static_cast<double> (barCount);
    const double spanLockedPerBar = static_cast<double> (lockedSpanNotes) / static_cast<double> (spanBars);
    const double lockedDensityRatio = songNotesPerBar > 0.5 ? (spanLockedPerBar / songNotesPerBar) : 1.0;
    const double leadPerBar = static_cast<double> (leadSpanNotes) / static_cast<double> (spanBars);
    const double leadBusyRatio = juce::jlimit (0.0, 3.0, leadPerBar / 6.0);

    int avoidLow = -1;
    int avoidHigh = -1;
    if (leadPitches.size() >= 3)
    {
        std::sort (leadPitches.begin(), leadPitches.end());
        const int medianPitch = leadPitches[leadPitches.size() / 2];
        avoidLow = juce::jmax (0, medianPitch - 5);
        avoidHigh = juce::jmin (127, medianPitch + 5);
    }

    double baseCreat = 0.50;
    double baseDens = 0.45;
    double baseExpr = 0.72;
    double chordBias = 1.35;

    if (genreId == "bolero")         { baseCreat = 0.48; baseDens = 0.45; baseExpr = 0.74; chordBias = 1.55; }
    else if (genreId == "ballad")    { baseCreat = 0.42; baseDens = 0.38; baseExpr = 0.78; chordBias = 1.50; }
    else if (genreId == "folk")      { baseCreat = 0.52; baseDens = 0.46; baseExpr = 0.82; chordBias = 1.40; }
    else if (genreId == "cinematic") { baseCreat = 0.58; baseDens = 0.55; baseExpr = 0.85; chordBias = 1.45; }
    else if (genreId == "jazz")      { baseCreat = 0.66; baseDens = 0.52; baseExpr = 0.76; chordBias = 1.65; }
    else if (genreId == "lofi")      { baseCreat = 0.44; baseDens = 0.36; baseExpr = 0.64; chordBias = 1.45; }

    double breathingBias = 0.20;
    double registerPenalty = 0.0;
    if (rhythmId == "breathing")
    {
        baseDens -= 0.14;
        breathingBias = 0.50;
        registerPenalty = 0.55;
    }
    else if (rhythmId == "steady")
    {
        baseCreat -= 0.06;
        breathingBias = 0.20;
    }
    else if (rhythmId == "syncopated")
    {
        baseCreat += 0.07;
        baseDens += 0.05;
        breathingBias = 0.30;
        registerPenalty = 0.45;
    }
    else if (rhythmId == "dense")
    {
        baseCreat += 0.04;
        baseDens += 0.16;
        breathingBias = 0.10;
    }

    // Context adaptation from the 3 analysis layers
    if (leadBusyRatio > 0.8)
    {
        baseDens -= juce::jmin (0.16, (leadBusyRatio - 0.8) * 0.10);
        breathingBias += 0.25;
        if (registerPenalty <= 0.0)
            registerPenalty = 0.45;
    }
    else if (lockedDensityRatio < 0.6 && nLocked > 0)
    {
        baseDens += 0.10;
    }

    if (nTargets >= 2)
        baseDens -= 0.06 * static_cast<double> (juce::jmin (3, nTargets - 1));

    if (nTargets > 0 && targetAnchorOnly == nTargets)
    {
        baseCreat = juce::jmin (baseCreat, 0.46);
        baseDens = juce::jmin (baseDens, 0.46);
    }

    const float finalCreat = static_cast<float> (juce::jlimit (0.15, 0.88, baseCreat));
    const float finalDens = static_cast<float> (juce::jlimit (0.15, 0.85, baseDens));
    const float finalExpr = static_cast<float> (juce::jlimit (0.30, 0.95, baseExpr));

    creativitySlider.setValue (finalCreat, juce::sendNotificationSync);
    densitySlider.setValue (finalDens, juce::sendNotificationSync);
    expressionSlider.setValue (finalExpr, juce::sendNotificationSync);

    auto& g = model().arrangerGuidance;
    g.active = true;
    g.genre = genreId;
    g.rhythm = rhythmId;
    g.lockedDensityRatio = lockedDensityRatio;
    g.leadBusyRatio = leadBusyRatio;
    g.breathingBias = breathingBias;
    g.registerPenalty = registerPenalty;
    g.avoidPitchLow = avoidLow;
    g.avoidPitchHigh = avoidHigh;
    g.chordBias = chordBias;

    juce::String noteRangeMsg;
    if (avoidLow >= 0 && registerPenalty > 0.0)
        noteRangeMsg = " | breathing around MIDI " + juce::String (avoidLow) + "-" + juce::String (avoidHigh);

    updateStatus ("Suggest: " + displayLabel
                      + " | span ratio " + juce::String (lockedDensityRatio, 2) + "x"
                      + (leadBusyRatio > 0.8 ? ", lead busy" : ", space open")
                      + noteRangeMsg,
                  teal);
    refreshEstimateHint();
}

void MidiMasterAudioProcessorEditor::generateMidi()
{
    std::vector<int> targets;
    for (const auto& slot : model().getSlots())
        if (isTicked (slot))
            targets.push_back (slot.slotIdx);

    if (targets.empty())
    {
        updateStatus ("Tick at least one instrument to generate in the selected bars.", amber);
        return;
    }

    const auto url = model().sidecarUrl;
    auto generationModel = model();
    if (previewActive)
        generationModel.getSlots() = exportSlots;
    generationModel.creativity = static_cast<float> (creativitySlider.getValue());
    generationModel.noteDensity = static_cast<float> (densitySlider.getValue());
    generationModel.expressionDepth = static_cast<float> (expressionSlider.getValue());
    model().creativity = generationModel.creativity;
    model().noteDensity = generationModel.noteDensity;
    model().expressionDepth = generationModel.expressionDepth;
    const int requestedVariants = juce::jlimit (1, 6, variantCountBox.getSelectedId());
    auto payload = generationModel.buildVariantsPayload (targets, requestedVariants);
    const auto progressionText = progressionEditor.getText().trim();
    if (progressionText.isNotEmpty())
    {
        juce::StringArray progression;
        progression.addTokens (progressionText, " ,;|", "\"");
        progression.removeEmptyStrings();
        const int selectedBars = model().maskEnd - model().maskStart + 1;
        if (progression.size() != selectedBars)
        {
            updateStatus ("Enter exactly " + juce::String (selectedBars) + " chord(s), one per selected bar.", amber);
            return;
        }
        if (auto* object = payload.getDynamicObject())
        {
            juce::Array<juce::var> chords;
            for (const auto& chord : progression)
                chords.add (chord);
            object->setProperty ("chords", chords);
        }
    }
    const auto revision = ++generationRevision;
    const int nTargets = static_cast<int> (targets.size());
    const int nBars = juce::jmax (1, model().maskEnd - model().maskStart + 1);
    const double estSec = estimateGenerationSeconds();
    generating = true;
    generateStartMs = juce::Time::getMillisecondCounterHiRes();
    generateEstimatedMs = estSec * 1000.0;
    generateButton.setEnabled (false);
    stopAudition();
    startTimer (50);
    updateStatus ("Generating " + juce::String (requestedVariants) + " ranked options (~"
                      + juce::String (juce::roundToInt (estSec)) + "s est) for "
                      + juce::String (nTargets) + " instrument(s), bars "
                      + juce::String (model().maskStart + 1) + "-"
                      + juce::String (model().maskEnd + 1) + "...",
                  amber);
    refreshFromModel();

    juce::Component::SafePointer<MidiMasterAudioProcessorEditor> safeThis (this);
    std::thread ([safeThis, url, payload, revision, nTargets, nBars, requestedVariants]
    {
        int httpStatus = 0;
        const auto result = postJson (url, "/generate", payload, httpStatus);
        const bool ok = httpStatus >= 200 && httpStatus < 300;
        juce::String error;
        if (! ok)
        {
            error = result.getProperty ("detail", {}).toString();
            if (error.isEmpty())
                error = httpStatus == 0 ? "Sidecar offline | run: python -m sidecar"
                                        : "Generation failed (HTTP " + juce::String (httpStatus) + ")";
        }

        std::vector<MidiMasterAudioProcessorEditor::VariantView> parsed;
        if (ok)
        {
            if (auto* array = result.getProperty ("variants", {}).getArray())
            {
                for (const auto& item : *array)
                {
                    VariantView variant;
                    variant.slots = item.getProperty ("slots", {});
                    variant.score = static_cast<double> (item.getProperty ("score", 0.0));
                    variant.temperature = static_cast<double> (item.getProperty ("temperature", 0.0));
                    variant.notes = static_cast<int> (item.getProperty ("generated_note_count", 0));
                    if (variant.slots.isArray() && ! variant.slots.getArray()->isEmpty())
                        parsed.push_back (std::move (variant));
                }
            }
            if (parsed.empty())
            {
                VariantView variant;
                variant.slots = result.getProperty ("slots", {});
                variant.score = 0.0;
                if (variant.slots.isArray() && ! variant.slots.getArray()->isEmpty())
                    parsed.push_back (std::move (variant));
            }
            if (parsed.empty())
                error = "Sidecar returned no variant slots";
        }

        juce::MessageManager::callAsync ([safeThis, parsed, error, revision, nTargets, nBars, requestedVariants] () mutable
        {
            if (safeThis == nullptr)
                return;
            const double actualSec = (juce::Time::getMillisecondCounterHiRes() - safeThis->generateStartMs) / 1000.0;
            safeThis->generating = false;
            if (! safeThis->auditioning)
                safeThis->stopTimer();
            safeThis->generateButton.setEnabled (true);
            if (revision != safeThis->generationRevision)
            {
                safeThis->updateStatus ("Generation result discarded after arrangement changed", amber);
                safeThis->refreshFromModel();
                return;
            }
            if (! error.isEmpty())
            {
                safeThis->updateStatus (error, amber);
                safeThis->refreshFromModel();
                return;
            }
            if (actualSec > 0.5)
            {
                const double units = static_cast<double> (juce::jmax (1, nTargets * nBars * requestedVariants));
                safeThis->lastSecPerUnit = juce::jlimit (0.1, 8.0, juce::jmax (0.2, actualSec - 1.0) / units);
            }

            auto previewModel = safeThis->model();
            if (safeThis->previewActive)
                previewModel.getSlots() = safeThis->exportSlots;
            juce::String mergeError;
            if (! previewModel.mergeGeneratedSlots (parsed.front().slots, mergeError, false, -1))
            {
                safeThis->updateStatus (mergeError.isNotEmpty() ? mergeError : "Could not preview variant", amber);
                return;
            }
            if (! safeThis->previewActive)
                safeThis->exportSlots = safeThis->model().getSlots();
            safeThis->model().getSlots() = previewModel.getSlots();
            safeThis->previewActive = true;
            safeThis->variants = std::move (parsed);
            safeThis->selectedVariant = 0;
            safeThis->acceptedVariant = -1;
            safeThis->model().setMode ("FIM Infill");
            safeThis->rebuildVariantButtons();
            if (! mergeError.isEmpty())
                safeThis->updateStatus (mergeError, amber);
            else
                safeThis->updateStatus (juce::String (static_cast<int> (safeThis->variants.size()))
                                            + " ranked options ready (" + juce::String (actualSec, 1)
                                            + "s) | click a version, then Drag or Export",
                                        teal);
            safeThis->refreshFromModel();
        });
    }).detach();
}

void MidiMasterAudioProcessorEditor::previewVariant (int index)
{
    if (index < 0 || index >= static_cast<int> (variants.size()))
        return;

    auto previewModel = model();
    if (previewActive)
        previewModel.getSlots() = exportSlots;
    juce::String error;
    if (! previewModel.mergeGeneratedSlots (variants[static_cast<size_t> (index)].slots, error, false, -1))
    {
        updateStatus (error.isNotEmpty() ? error : "Could not audition this variant", amber);
        return;
    }
    if (! previewActive)
        exportSlots = model().getSlots();
    model().getSlots() = previewModel.getSlots();
    previewActive = true;
    selectedVariant = index;
    acceptedVariant = -1;
    model().setMode ("FIM Infill");
    rebuildVariantButtons();
    refreshFromModel();
    startAudition();
    updateStatus ("Selected variant " + juce::String (index + 1) + " | score "
                      + juce::String (variants[static_cast<size_t> (index)].score, 2)
                      + " | ready to Drag or Export",
                  teal);
}

void MidiMasterAudioProcessorEditor::startAudition()
{
    if (! auditionEvents.empty() && auditionPausedMs > 0.0)
    {
        auditionStartMs = juce::Time::getMillisecondCounterHiRes() - auditionPausedMs;
        auditioning = true;
        model().auditionPlaying = true;
        playButton.setActive (true);
        startTimer (16);
        repaint();
        return;
    }
    stopAudition();
    auditionPausedMs = 0.0;
    auditionCursor = 0;
    auditionEvents.clear();
    auditionEvents.clear();

    const double bpm = juce::jlimit (20.0, 400.0, model().dawSync ? model().hostBpm : model().manualBpm);
    const double ticksPerBeat = juce::jmax (1, model().ticksPerBeat);
    const double msPerTick = 60000.0 / (bpm * ticksPerBeat);

    std::map<int, int> programByChannel;
    for (const auto& slot : model().getSlots())
    {
        if (slot.isMuted() || slot.notes.empty())
            continue;
        const int channel = juce::jlimit (1, 16, slot.isDrum ? 10 : slot.channel);
        programByChannel[channel] = slot.isDrum ? 0 : midimaster::gmProgramForInstrument (slot.instId);
        for (const auto& note : slot.notes)
        {
            AuditionEvent on;
            on.timeMs = juce::jmax (0.0, static_cast<double> (note.startTicks) * msPerTick);
            on.order = 2;
            on.isNoteOn = true;
            on.channel = channel;
            on.pitch = juce::jlimit (0, 127, note.pitch);
            on.velocity = juce::jlimit (1, 127, note.velocity);
            auditionEvents.push_back (on);

            AuditionEvent off = on;
            off.timeMs = on.timeMs + juce::jmax (10.0, static_cast<double> (note.durTicks) * msPerTick);
            off.order = 1;
            off.isNoteOn = false;
            auditionEvents.push_back (off);
        }
    }

    for (const auto& [channel, program] : programByChannel)
    {
        AuditionEvent programEvent;
        programEvent.timeMs = 0.0;
        programEvent.order = 0;
        programEvent.isProgram = true;
        programEvent.channel = channel;
        programEvent.program = program;
        auditionEvents.push_back (programEvent);
    }

    if (auditionEvents.empty())
    {
        updateStatus ("Nothing to audition yet - Generate or Open .mid first.", amber);
        return;
    }

    std::sort (auditionEvents.begin(), auditionEvents.end(),
               [] (const AuditionEvent& a, const AuditionEvent& b)
               {
                   if (a.timeMs != b.timeMs)
                       return a.timeMs < b.timeMs;
                   return a.order < b.order;
               });

    auditionEndMs = auditionEvents.back().timeMs;
    auditionCursor = 0;
    auditionPausedMs = 0.0;
    auditionStartMs = juce::Time::getMillisecondCounterHiRes();
    auditioning = true;
    model().auditionPlaying = true;
    playButton.setActive (true);
    startTimer (16);
    repaint();
}

void MidiMasterAudioProcessorEditor::stopAudition()
{
    if (auditioning)
    {
        if (! generating)
            stopTimer();
        auditioning = false;
    }
    audioProcessor.enqueueWorkerAllNotesOff();
    model().auditionPlaying = false;
    playButton.setActive (false);
    repaint();
}

double MidiMasterAudioProcessorEditor::currentPlayheadMs() const noexcept
{
    if (auditioning)
        return juce::jmax (0.0, juce::Time::getMillisecondCounterHiRes() - auditionStartMs);
    return juce::jmax (0.0, auditionPausedMs);
}

double MidiMasterAudioProcessorEditor::totalArrangementMs() const noexcept
{
    const double bpm = juce::jlimit (20.0, 400.0, model().dawSync ? model().hostBpm : model().manualBpm);
    const double ticksPerBeat = juce::jmax (1, model().ticksPerBeat);
    const double msPerTick = 60000.0 / (bpm * ticksPerBeat);
    const double arrangementMs = static_cast<double> (juce::jmax (1, model().totalBars))
                                 * static_cast<double> (juce::jmax (1, model().getBarTicks())) * msPerTick;
    return juce::jmax (arrangementMs, auditionEndMs);
}

float MidiMasterAudioProcessorEditor::getGridBarWidth (int viewportWidth) const noexcept
{
    const int barCount = juce::jmax (1, model().totalBars);
    const float baseWidth = static_cast<float> (juce::jmax (1, viewportWidth)) / static_cast<float> (barCount);
    return baseWidth * static_cast<float> (gridZoom);
}

void MidiMasterAudioProcessorEditor::setGridZoom (double newZoom, double anchorScreenX)
{
    const int x0 = trackHeaderWidth();
    const int viewportWidth = juce::jmax (1, getWidth() - 8 - x0);
    const double clampedZoom = juce::jlimit (1.0, 24.0, newZoom);
    const float oldBarW = getGridBarWidth (viewportWidth);
    const double anchorLocalX = anchorScreenX >= static_cast<double> (x0)
        ? (anchorScreenX - static_cast<double> (x0))
        : static_cast<double> (viewportWidth) * 0.5;
    const double anchorBar = (gridScrollX + anchorLocalX) / juce::jmax (0.001f, oldBarW);

    gridZoom = clampedZoom;
    const float newBarW = getGridBarWidth (viewportWidth);
    const double totalWidth = static_cast<double> (juce::jmax (1, model().totalBars)) * static_cast<double> (newBarW);
    const double maxScroll = juce::jmax (0.0, totalWidth - static_cast<double> (viewportWidth));
    gridScrollX = gridZoom <= 1.001
        ? 0.0
        : juce::jlimit (0.0, maxScroll, anchorBar * static_cast<double> (newBarW) - anchorLocalX);
    repaint();
}

void MidiMasterAudioProcessorEditor::seekAudition (double fraction)
{
    const double totalMs = auditionEndMs > 0.0 ? auditionEndMs : totalArrangementMs();
    seekAuditionToMs (juce::jlimit (0.0, 1.0, fraction) * totalMs);
}

void MidiMasterAudioProcessorEditor::seekAuditionToMs (double targetMs)
{
    const bool wasEmpty = auditionEvents.empty();
    if (wasEmpty)
    {
        startAudition();
        if (auditionEvents.empty())
            return;
    }

    const double clampedMs = juce::jlimit (0.0, juce::jmax (1.0, auditionEndMs), targetMs);
    auditionCursor = static_cast<size_t> (std::lower_bound (
        auditionEvents.begin(), auditionEvents.end(), clampedMs,
        [] (const AuditionEvent& event, double time) { return event.timeMs < time; }) - auditionEvents.begin());
    audioProcessor.enqueueWorkerAllNotesOff();
    if (auditioning)
    {
        auditionStartMs = juce::Time::getMillisecondCounterHiRes() - clampedMs;
        auditionPausedMs = 0.0;
    }
    else
    {
        auditionPausedMs = clampedMs;
    }
    repaint();
}

void MidiMasterAudioProcessorEditor::seekAuditionAtGridX (int mouseX)
{
    const int x0 = trackHeaderWidth();
    const int viewportWidth = juce::jmax (1, getWidth() - 8 - x0);
    const float barW = getGridBarWidth (viewportWidth);
    const double barPos = (static_cast<double> (mouseX - x0) + gridScrollX) / juce::jmax (0.001f, barW);
    const double bpm = juce::jlimit (20.0, 400.0, model().dawSync ? model().hostBpm : model().manualBpm);
    const double ticksPerBeat = juce::jmax (1, model().ticksPerBeat);
    const double msPerBar = static_cast<double> (juce::jmax (1, model().getBarTicks())) * (60000.0 / (bpm * ticksPerBeat));
    seekAuditionToMs (juce::jmax (0.0, barPos) * msPerBar);
}

void MidiMasterAudioProcessorEditor::dispatchAuditionEvent (const AuditionEvent& event)
{
    if (event.isProgram)
        audioProcessor.enqueueWorkerProgramChange (event.channel, event.program, 0);
    else
        audioProcessor.enqueueWorkerMidiNote (event.channel, event.pitch, event.isNoteOn ? event.velocity : 0,
                                              event.isNoteOn, 0);
}

void MidiMasterAudioProcessorEditor::timerCallback()
{
    if (generating)
    {
        const double elapsedSec = juce::jmax (0.0, (juce::Time::getMillisecondCounterHiRes() - generateStartMs) / 1000.0);
        const double estSec = juce::jmax (1.0, generateEstimatedMs / 1000.0);
        const double remSec = juce::jmax (0.0, estSec - elapsedSec);
        variantHintLabel.setText ("Generating... " + juce::String (juce::roundToInt (elapsedSec)) + "s elapsed"
                                      + (remSec > 0.5 ? "  |  ~" + juce::String (juce::roundToInt (remSec)) + "s left"
                                                      : "  |  finishing up..."),
                                  juce::dontSendNotification);
        repaint();
    }

    if (! auditioning)
        return;

    const double elapsed = juce::Time::getMillisecondCounterHiRes() - auditionStartMs;
    while (auditionCursor < auditionEvents.size()
           && auditionEvents[auditionCursor].timeMs <= elapsed + 12.0)
    {
        if (audioProcessor.getPendingWorkerMidiCount() > 900)
            return;
        dispatchAuditionEvent (auditionEvents[auditionCursor]);
        ++auditionCursor;
    }

    if (auditionCursor >= auditionEvents.size() && elapsed > auditionEndMs + 250.0)
    {
        auditionPausedMs = 0.0;
        auditionCursor = 0;
        stopAudition();
        return;
    }

    repaint();
}

juce::Rectangle<int> MidiMasterAudioProcessorEditor::topHeaderBounds()       { return { 0, 0, 1120, 56 }; }
juce::Rectangle<int> MidiMasterAudioProcessorEditor::chordRulerBounds()      { return { 0, 56, 1120, 68 }; }
juce::Rectangle<int> MidiMasterAudioProcessorEditor::matrixBounds()          { return { 0, 124, 1120, 508 }; }
juce::Rectangle<int> MidiMasterAudioProcessorEditor::bottomDockBounds()      { return { 0, 632, 1120, 88 }; }
juce::Colour MidiMasterAudioProcessorEditor::lockColour()                    { return teal; }
juce::Colour MidiMasterAudioProcessorEditor::infillColour()                  { return amber; }
juce::Colour MidiMasterAudioProcessorEditor::expressionColour()              { return purple; }

void MidiMasterAudioProcessorEditor::paint (juce::Graphics& g)
{
    renderedNoteRects = 0;
    renderedBendPoints = 0;
    renderedSustainEvents = 0;

    g.fillAll (background);
    const auto bounds = getLocalBounds();
    const auto header = topHeaderBounds().withWidth (bounds.getWidth());
    const auto ruler = chordRulerBounds().withWidth (bounds.getWidth());
    const auto matrix = matrixBounds().withWidth (bounds.getWidth());
    const auto dock = bottomDockBounds().withWidth (bounds.getWidth());

    for (auto [area, colour] : { std::pair { header, panel }, std::pair { ruler, panel.withAlpha (0.78f) },
                                 std::pair { matrix, background }, std::pair { dock, panel } })
    {
        g.setColour (colour);
        g.fillRect (area);
        g.setColour (panelEdge);
        g.drawHorizontalLine (area.getBottom() - 1, 0.0f, static_cast<float> (bounds.getWidth()));
    }

    paintChordRuler (g, ruler);
    paintPianoRoll (g, matrix);
    paintSlotRows (g, matrix);
    paintVariantDock (g, dock);

    g.setColour (panelEdge);
    g.drawRoundedRectangle (juce::Rectangle<float> (10.0f, 132.0f, 1100.0f, 492.0f), 8.0f, 1.0f);
}

void MidiMasterAudioProcessorEditor::paintPlayhead (juce::Graphics& g, int x0, int x1,
                                                    int topY, int bottomY, float barWidth) const
{
    const double bpm = juce::jlimit (20.0, 400.0, model().dawSync ? model().hostBpm : model().manualBpm);
    const double ticksPerBeat = juce::jmax (1, model().ticksPerBeat);
    const double msPerBar = static_cast<double> (juce::jmax (1, model().getBarTicks())) * (60000.0 / (bpm * ticksPerBeat));
    if (msPerBar <= 0.0)
        return;

    const double barPos = currentPlayheadMs() / msPerBar;
    const float playheadX = static_cast<float> (x0)
                            + static_cast<float> (barPos) * barWidth
                            - static_cast<float> (gridScrollX);
    if (playheadX < static_cast<float> (x0) - 6.0f || playheadX > static_cast<float> (x1) + 6.0f)
        return;

    const juce::Colour playheadColour (0xfff43f5e);
    g.setColour (playheadColour);
    g.drawLine (playheadX, static_cast<float> (topY), playheadX, static_cast<float> (bottomY), 2.0f);

    juce::Path cap;
    cap.addTriangle (playheadX - 5.0f, static_cast<float> (topY),
                     playheadX + 5.0f, static_cast<float> (topY),
                     playheadX, static_cast<float> (topY + 7));
    g.fillPath (cap);
}

void MidiMasterAudioProcessorEditor::paintChordRuler (juce::Graphics& g, juce::Rectangle<int> area)
{
    const auto& arrangement = model();
    const int left = trackHeaderWidth();
    const int right = area.getWidth() - 8;
    const int viewportWidth = juce::jmax (1, right - left);
    const int barCount = juce::jmax (1, arrangement.totalBars);
    const float barWidth = getGridBarWidth (viewportWidth);

    g.setColour (juce::Colour (0xff94a3b8));
    g.setFont (juce::FontOptions (10.0f, juce::Font::bold));
    g.drawText ("DRAG BARS TO FILL", 20, area.getY() + 6, left - 30, 14, juce::Justification::centredLeft);
    g.setFont (juce::FontOptions (9.5f));
    g.setColour (juce::Colour (0xffcbd5e1));
    const int maskStart = juce::jlimit (0, barCount - 1, arrangement.getMaskStart());
    const int maskEnd = juce::jlimit (maskStart, barCount, arrangement.getMaskEnd());
    g.drawText (arrangement.getTimeSignature() + "  |  " + juce::String (barCount) + " bars  |  selected "
                    + juce::String (maskStart + 1) + "-" + juce::String (juce::jmin (barCount, maskEnd + 1)),
                20, area.getY() + 22, left - 30, 14, juce::Justification::centredLeft);

    juce::Graphics::ScopedSaveState clipState (g);
    g.reduceClipRegion (juce::Rectangle<int> (left, area.getY(), viewportWidth, area.getHeight()));

    const float scroll = static_cast<float> (gridScrollX);
    const float maskX1 = static_cast<float> (left) + static_cast<float> (maskStart) * barWidth - scroll;
    const float maskX2 = static_cast<float> (left) + static_cast<float> (juce::jmin (barCount, maskEnd + 1)) * barWidth - scroll;
    g.setColour (amber.withAlpha (0.12f));
    g.fillRect (juce::Rectangle<float> (maskX1, static_cast<float> (area.getY() + 2),
                                         juce::jmax (2.0f, maskX2 - maskX1), static_cast<float> (area.getHeight() - 4)));
    drawDashedVertical (g, maskX1, static_cast<float> (area.getY() + 2), static_cast<float> (area.getBottom() - 2), amber);
    drawDashedVertical (g, maskX2, static_cast<float> (area.getY() + 2), static_cast<float> (area.getBottom() - 2), amber);

    const auto& raw = arrangement.getRawChords();
    const auto& normalized = arrangement.getNormalizedChords();
    const int stride = barWidth >= 30.0f ? 1 : juce::jmax (1, static_cast<int> (std::ceil (30.0f / juce::jmax (1.0f, barWidth))));
    g.setFont (juce::FontOptions (10.0f));
    for (int bar = 0; bar < barCount; bar += stride)
    {
        const float x = static_cast<float> (left) + static_cast<float> (bar) * barWidth - scroll;
        if (x + barWidth * static_cast<float> (stride) < static_cast<float> (left) || x > static_cast<float> (right))
            continue;
        g.setColour (juce::Colour (0xff334155));
        g.drawVerticalLine (static_cast<int> (x), static_cast<float> (area.getY() + 2), static_cast<float> (area.getBottom() - 2));
        const auto text = chordDisplayText (bar < raw.size() ? raw[bar] : juce::String(),
                                            bar < normalized.size() ? normalized[bar] : juce::String());
        if (barWidth >= 24.0f)
        {
            g.setColour (bar >= maskStart && bar <= maskEnd ? juce::Colour (0xfffbbf24) : juce::Colour (0xff94a3b8));
            g.drawText (text, static_cast<int> (x + 2), area.getY() + 38,
                        static_cast<int> (barWidth) - 3, 18, juce::Justification::centredLeft, true);
        }
    }

    paintPlayhead (g, left, right, area.getY() + 2, area.getBottom(), barWidth);
}

void MidiMasterAudioProcessorEditor::paintSlotRows (juce::Graphics& g, juce::Rectangle<int> area)
{
    const auto& arrangement = model();
    const auto& slots = arrangement.getSlots();
    const int leftWidth = trackHeaderWidth();

    g.setColour (panel.withAlpha (0.55f));
    g.fillRect (juce::Rectangle<int> (0, area.getY(), leftWidth, area.getHeight()));
    g.setColour (panelEdge);
    g.drawVerticalLine (leftWidth - 1, static_cast<float> (area.getY()), static_cast<float> (area.getBottom()));

    const int top = area.getY() + 72;
    const int available = area.getBottom() - 12 - top;
    const int rowHeight = slots.empty() ? 25
                                        : juce::jlimit (22, 27, available / static_cast<int> (slots.size()));

    int y = top;
    for (const auto& slot : slots)
    {
        if (y + rowHeight > area.getBottom() - 6)
            break;
        const bool active = isTicked (slot);
        g.setColour (slot.slotIdx == arrangement.activeSlot ? juce::Colour (0xff1c1c24)
                                                            : (slot.slotIdx % 2 == 0 ? juce::Colour (0xff141419)
                                                                                     : juce::Colour (0xff101014)));
        g.fillRect (4, y, leftWidth - 10, rowHeight - 1);
        g.setColour (stateColour (slot.state).withAlpha (slot.isMuted() ? 0.35f : 0.95f));
        g.fillRect (4, y, 3, rowHeight - 1);
        if (active)
        {
            g.setColour (amber.withAlpha (0.10f));
            g.fillRect (12, y + 1, leftWidth - 22, rowHeight - 3);
        }
        y += rowHeight;
    }

    if (slots.empty())
    {
        g.setColour (mutedText);
        g.setFont (juce::FontOptions (11.0f));
        g.drawText ("Open a .mid file to list its instruments", 14, top + 10, leftWidth - 28, 40,
                    juce::Justification::topLeft, true);
    }
}

void MidiMasterAudioProcessorEditor::paintPianoRoll (juce::Graphics& g, juce::Rectangle<int> area)
{
    const auto& arrangement = model();
    const auto& slots = arrangement.getSlots();
    const int x0 = trackHeaderWidth();
    const int x1 = area.getWidth() - 8;
    const int y0 = area.getY() + 72;
    const int y1 = area.getBottom() - 24;
    if (x1 <= x0 || y1 <= y0)
        return;

    const int viewportWidth = x1 - x0;
    g.setColour (juce::Colour (0xff0e0e12));
    g.fillRect (juce::Rectangle<int> (x0, area.getY(), viewportWidth, area.getHeight()));

    const int barCount = juce::jmax (1, arrangement.totalBars);
    const float barWidth = getGridBarWidth (viewportWidth);
    const float scroll = static_cast<float> (gridScrollX);
    const int maskStart = juce::jlimit (0, barCount - 1, arrangement.getMaskStart());
    const int maskEnd = juce::jlimit (maskStart, barCount, arrangement.getMaskEnd());
    const int totalNotes = arrangement.totalNoteCount();

    {
        juce::Graphics::ScopedSaveState clipState (g);
        g.reduceClipRegion (juce::Rectangle<int> (x0, y0, viewportWidth, y1 - y0));

        const float maskX1 = static_cast<float> (x0) + static_cast<float> (maskStart) * barWidth - scroll;
        const float maskX2 = static_cast<float> (x0) + static_cast<float> (juce::jmin (barCount, maskEnd + 1)) * barWidth - scroll;
        g.setColour (amber.withAlpha (0.07f));
        g.fillRect (juce::Rectangle<float> (maskX1, static_cast<float> (y0), juce::jmax (2.0f, maskX2 - maskX1),
                                             static_cast<float> (y1 - y0)));
        drawDashedVertical (g, maskX1, static_cast<float> (y0), static_cast<float> (y1), amber);
        drawDashedVertical (g, maskX2, static_cast<float> (y0), static_cast<float> (y1), amber);

        g.setColour (juce::Colour (0xff1a1a21));
        const int barStride = barWidth >= 14.0f ? 1 : juce::jmax (1, static_cast<int> (std::ceil (14.0f / juce::jmax (1.0f, barWidth))));
        for (int bar = 0; bar <= barCount; bar += barStride)
        {
            const auto x = static_cast<int> (static_cast<float> (x0) + static_cast<float> (bar) * barWidth - scroll);
            if (x < x0 || x > x1)
                continue;
            g.drawVerticalLine (x, static_cast<float> (y0), static_cast<float> (y1));
        }
        for (int line = 0; line <= 12; ++line)
            g.drawHorizontalLine (y0 + (y1 - y0) * line / 12, static_cast<float> (x0), static_cast<float> (x1));

        int minPitch = 127;
        int maxPitch = 0;
        for (const auto& slot : slots)
        {
            if (slot.isMuted())
                continue;
            for (const auto& note : slot.notes)
            {
                minPitch = juce::jmin (minPitch, note.pitch);
                maxPitch = juce::jmax (maxPitch, note.pitch);
            }
        }
        if (minPitch > maxPitch)
        {
            minPitch = 48;
            maxPitch = 84;
        }
        minPitch = juce::jmax (0, minPitch - 2);
        maxPitch = juce::jmin (127, maxPitch + 2);
        const int pitchSpan = juce::jmax (1, maxPitch - minPitch);
        const float rollHeight = static_cast<float> (y1 - y0);

        const int activeSlot = arrangement.activeSlot;
        const int barTicks = juce::jmax (1, arrangement.getBarTicks());

        const int drawBudget = (totalNotes > 1500 && gridZoom <= 1.5) ? 600 : totalNotes;
        int drawnSoFar = 0;

        for (const auto& slot : slots)
        {
            if (slot.isMuted())
                continue;
            const bool active = slot.slotIdx == activeSlot;
            const int step = (totalNotes > 1500 && gridZoom <= 1.5 && slot.notes.size() > 150)
                ? static_cast<int> (slot.notes.size() / 150)
                : 1;
            for (size_t ni = 0; ni < slot.notes.size() && drawnSoFar < drawBudget; ni += static_cast<size_t> (step))
            {
                const auto& note = slot.notes[ni];
                const float x = static_cast<float> (x0)
                                + static_cast<float> (note.startTicks) / static_cast<float> (barTicks) * barWidth
                                - scroll;
                const float width = juce::jmax (2.0f, static_cast<float> (note.durTicks)
                                                         / static_cast<float> (barTicks) * barWidth);
                if (x + width < static_cast<float> (x0) || x > static_cast<float> (x1))
                    continue;
                const float y = static_cast<float> (y1)
                                - (static_cast<float> (note.pitch - minPitch) / static_cast<float> (pitchSpan)) * rollHeight;
                g.setColour (teal.withAlpha (active ? 0.92f : 0.24f));
                g.fillRoundedRectangle (x, y - 1.5f, width, active ? 4.0f : 3.0f, 1.2f);
                if (active)
                    ++renderedNoteRects;
                ++drawnSoFar;
            }
        }

        const auto* active = arrangement.findSlot (activeSlot);
        if (active != nullptr && ! active->isMuted())
        {
            const auto expression = expressionColour();
            for (const auto& bend : active->pitchBends)
            {
                const float x = static_cast<float> (x0)
                                + static_cast<float> (bend.timeTicks) / static_cast<float> (barTicks) * barWidth
                                - scroll;
                if (x < static_cast<float> (x0) || x > static_cast<float> (x1))
                    continue;
                const float y = static_cast<float> (y1 - 14)
                                - (static_cast<float> (bend.value) / 8192.0f) * 10.0f;
                g.setColour (expression);
                g.fillEllipse (x - 2.0f, y - 2.0f, 4.0f, 4.0f);
                ++renderedBendPoints;
            }
            for (const auto& sustain : active->sustains)
            {
                const float x = static_cast<float> (x0)
                                + static_cast<float> (sustain.timeTicks) / static_cast<float> (barTicks) * barWidth
                                - scroll;
                if (x + barWidth < static_cast<float> (x0) || x > static_cast<float> (x1))
                    continue;
                g.setColour (expression.withAlpha (0.85f));
                g.fillRoundedRectangle (x, static_cast<float> (y1 - 6), juce::jmax (4.0f, barWidth * 0.15f), 2.5f, 1.0f);
                ++renderedSustainEvents;
            }
        }

        paintPlayhead (g, x0, x1, y0, y1, barWidth);
    }

    g.setColour (juce::Colour (0xff64748b));
    g.setFont (juce::FontOptions (9.5f));
    const juce::String zoomLabel = gridZoom > 1.05 ? "  |  zoom " + juce::String (gridZoom, 1) + "x" : "";
    const juce::String summaryText = totalNotes > 0
        ? "GRID: click to seek  |  Ctrl+Wheel zoom  |  " + juce::String (totalNotes) + " notes" + zoomLabel
        : "OPEN .MID TO START | selected bars will be filled";
    g.drawText (summaryText, x0 + 8, y1 + 4, viewportWidth - 16, 16, juce::Justification::centredLeft);
}

void MidiMasterAudioProcessorEditor::paintVariantDock (juce::Graphics& g, juce::Rectangle<int> area)
{
    juce::ignoreUnused (area);
    const float x = 18.0f;
    const float width = static_cast<float> (getWidth() - 36);
    const float y = 650.0f;
    g.setColour (panelEdge);
    g.fillRoundedRectangle (x, y, width, 5.0f, 2.5f);
    if (generating)
    {
        const double elapsedMs = juce::jmax (0.0, juce::Time::getMillisecondCounterHiRes() - generateStartMs);
        const double estMs = juce::jmax (1000.0, generateEstimatedMs);
        const float progress = static_cast<float> (juce::jlimit (0.04, 0.95, elapsedMs / estMs));
        g.setColour (amber.withAlpha (0.28f));
        g.fillRoundedRectangle (x, y, width, 5.0f, 2.5f);
        g.setColour (amber);
        g.fillRoundedRectangle (x, y, width * progress, 5.0f, 2.5f);
    }
    else
    {
        const double totalMs = juce::jmax (1.0, auditionEndMs);
        const double positionMs = auditioning
            ? juce::Time::getMillisecondCounterHiRes() - auditionStartMs
            : auditionPausedMs;
        const float playhead = static_cast<float> (juce::jlimit (0.0, 1.0, positionMs / totalMs));
        g.setColour (teal);
        g.fillRoundedRectangle (x, y, width * playhead, 5.0f, 2.5f);
        g.setColour (juce::Colours::white);
        g.fillEllipse (x + width * playhead - 4.0f, y - 1.5f, 8.0f, 8.0f);
    }
    if (! variants.empty())
    {
        const auto& variant = variants[static_cast<size_t> (juce::jlimit (0, static_cast<int> (variants.size()) - 1,
                                                                         juce::jmax (0, selectedVariant)))];
        g.setColour (juce::Colour (0xffcbd5e1));
        g.setFont (juce::FontOptions (9.5f));
        g.drawText ("variant notes: " + juce::String (variant.notes)
                        + " | temp " + juce::String (variant.temperature, 2),
                    900, 638, 200, 12, juce::Justification::centredRight);
    }
}

void MidiMasterAudioProcessorEditor::resized()
{
    titleLabel.setBounds (16, 8, 190, 40);
    importButton.setBounds (210, 12, 110, 32);
    soundFontButton.setBounds (328, 12, 200, 32);
    deviceBox.setBounds (534, 12, 114, 32);
    playButton.setBounds (656, 12, 54, 32);
    stopButton.setBounds (716, 12, 54, 32);
    statusLabel.setBounds (780, 12, 326, 32);

    tracksLabel.setBounds (16, 132, 270, 18);
    addInstrumentBox.setBounds (16, 154, 190, 26);
    addInstrumentButton.setBounds (210, 154, 64, 26);
    progressionLabel.setBounds (300, 144, 280, 14);
    progressionEditor.setBounds (300, 162, 280, 26);

    arrangerLabel.setBounds (588, 144, 68, 14);
    suggestButton.setBounds (588, 162, 68, 26);

    creativityLabel.setBounds (664, 144, 108, 14);
    creativitySlider.setBounds (660, 160, 114, 28);
    densityLabel.setBounds (776, 144, 108, 14);
    densitySlider.setBounds (772, 160, 114, 28);
    expressionLabel.setBounds (888, 144, 108, 14);
    expressionSlider.setBounds (884, 160, 114, 28);

    zoomOutButton.setBounds (1006, 162, 28, 26);
    zoomFitButton.setBounds (1037, 162, 34, 26);
    zoomInButton.setBounds (1074, 162, 28, 26);

    variantHintLabel.setBounds (16, 634, 860, 14);
    variantCountBox.setBounds (16, 660, 98, 28);
    generateButton.setBounds (120, 656, 96, 34);
    for (int i = 0; i < 6; ++i)
        variantButtons[i].setBounds (222 + i * 89, 656, 85, 34);
    exportInfillButton.setBounds (762, 656, 82, 34);
    exportFullButton.setBounds (848, 656, 80, 34);
    dragInfillButton.setBounds (934, 656, 84, 34);
    dragFullButton.setBounds (1022, 656, 82, 34);

    layoutLayerRows();
}

void MidiMasterAudioProcessorEditor::mouseDown (const juce::MouseEvent& e)
{
    if (e.y >= 646 && e.y <= 655 && e.x >= 18 && e.x <= getWidth() - 18)
    {
        scrubDragging = true;
        seekAudition (static_cast<double> (e.x - 18) / static_cast<double> (getWidth() - 36));
        return;
    }
    const auto ruler = chordRulerBounds().withWidth (getWidth());
    const int left = trackHeaderWidth();
    const int right = getWidth() - 8;
    if (ruler.contains (e.getPosition()) && e.x >= left && e.x <= right)
    {
        const int barCount = juce::jmax (1, model().totalBars);
        const float barWidth = getGridBarWidth (right - left);
        const int bar = juce::jlimit (0, barCount - 1,
                                      static_cast<int> ((static_cast<double> (e.x - left) + gridScrollX)
                                                        / juce::jmax (0.001f, barWidth)));
        dragAnchorBar = bar;
        ++generationRevision;
        model().setMaskSpan (bar, bar);
        refreshEstimateHint();
        updateStatus ("Selected bar " + juce::String (bar + 1) + " | drag to extend the range", amber);
        repaint();
        return;
    }

    const auto matrix = matrixBounds().withWidth (getWidth());
    const int gridTop = matrix.getY() + 72;
    const int gridBottom = matrix.getBottom() - 24;
    if (e.x >= left && e.x <= right && e.y >= gridTop && e.y <= gridBottom)
    {
        gridScrubDragging = true;
        seekAuditionAtGridX (e.x);
    }
}

void MidiMasterAudioProcessorEditor::mouseDrag (const juce::MouseEvent& e)
{
    if (scrubDragging)
    {
        seekAudition (static_cast<double> (juce::jlimit (18, getWidth() - 18, e.x) - 18)
                      / static_cast<double> (getWidth() - 36));
        return;
    }
    if (gridScrubDragging)
    {
        seekAuditionAtGridX (juce::jlimit (trackHeaderWidth(), getWidth() - 8, e.x));
        return;
    }
    const auto ruler = chordRulerBounds().withWidth (getWidth());
    const int left = trackHeaderWidth();
    const int right = getWidth() - 8;
    if (e.y >= ruler.getY() && e.y <= ruler.getBottom() + 40 && e.x >= left)
    {
        const int barCount = juce::jmax (1, model().totalBars);
        const float barWidth = getGridBarWidth (right - left);
        const int bar = juce::jlimit (0, barCount - 1,
                                      static_cast<int> ((static_cast<double> (juce::jlimit (left, right, e.x) - left) + gridScrollX)
                                                        / juce::jmax (0.001f, barWidth)));
        const int bStart = juce::jmin (dragAnchorBar, bar);
        const int bEnd = juce::jmax (dragAnchorBar, bar);
        model().setMaskSpan (bStart, bEnd);
        refreshEstimateHint();
        updateStatus ("Selected bars " + juce::String (bStart + 1) + "-" + juce::String (bEnd + 1), amber);
        repaint();
    }
}

void MidiMasterAudioProcessorEditor::mouseUp (const juce::MouseEvent&)
{
    scrubDragging = false;
    gridScrubDragging = false;
}

bool MidiMasterAudioProcessorEditor::keyPressed (const juce::KeyPress& key)
{
    if (progressionEditor.hasKeyboardFocus (true))
        return false;

    if (key == juce::KeyPress::spaceKey)
    {
        if (auditioning)
        {
            auditionPausedMs = juce::Time::getMillisecondCounterHiRes() - auditionStartMs;
            stopAudition();
        }
        else
        {
            startAudition();
        }
        return true;
    }
    if (key == juce::KeyPress::escapeKey || key == juce::KeyPress::homeKey)
    {
        auditionPausedMs = 0.0;
        auditionCursor = 0;
        stopAudition();
        return true;
    }
    if (key.getModifiers().isCommandDown())
    {
        const auto ch = juce::CharacterFunctions::toLowerCase (key.getTextCharacter());
        if (ch == 'o') { importMidi(); return true; }
        if (ch == 'g') { generateMidi(); return true; }
        if (ch == 'e') { exportMidi (key.getModifiers().isShiftDown()); return true; }
        if (ch == '=' || ch == '+') { setGridZoom (gridZoom * 1.35); return true; }
        if (ch == '-') { setGridZoom (gridZoom / 1.35); return true; }
        if (ch == '0') { setGridZoom (1.0); return true; }
    }
    if (key == juce::KeyPress::leftKey || key == juce::KeyPress::rightKey)
    {
        const double bpm = juce::jlimit (20.0, 400.0, model().dawSync ? model().hostBpm : model().manualBpm);
        const double ticksPerBeat = juce::jmax (1, model().ticksPerBeat);
        const double msPerBar = static_cast<double> (juce::jmax (1, model().getBarTicks())) * (60000.0 / (bpm * ticksPerBeat));
        const double step = key == juce::KeyPress::rightKey ? msPerBar : -msPerBar;
        seekAuditionToMs (currentPlayheadMs() + step);
        return true;
    }

    const auto c = key.getTextCharacter();
    if (c >= '1' && c <= '6')
    {
        const int idx = static_cast<int> (c - '1');
        if (idx < static_cast<int> (variants.size()))
        {
            previewVariant (idx);
            return true;
        }
    }
    if (c == 'g' || c == 'G')
    {
        generateMidi();
        return true;
    }

    return false;
}

void MidiMasterAudioProcessorEditor::mouseWheelMove (const juce::MouseEvent& e,
                                                     const juce::MouseWheelDetails& wheel)
{
    const int left = trackHeaderWidth();
    const int right = getWidth() - 8;
    const auto matrix = matrixBounds().withWidth (getWidth());
    const auto ruler = chordRulerBounds().withWidth (getWidth());
    const bool overTimeline = e.x >= left && e.x <= right
        && (ruler.contains (e.getPosition()) || (e.y >= matrix.getY() + 72 && e.y <= matrix.getBottom()));
    if (! overTimeline)
    {
        AudioProcessorEditor::mouseWheelMove (e, wheel);
        return;
    }

    if (e.mods.isCtrlDown() || e.mods.isCommandDown())
    {
        const double factor = wheel.deltaY >= 0.0f ? 1.25 : 0.8;
        setGridZoom (gridZoom * factor, static_cast<double> (e.x));
        return;
    }

    if (gridZoom > 1.001)
    {
        const int viewportWidth = juce::jmax (1, right - left);
        const float barW = getGridBarWidth (viewportWidth);
        const double totalWidth = static_cast<double> (juce::jmax (1, model().totalBars)) * static_cast<double> (barW);
        const double maxScroll = juce::jmax (0.0, totalWidth - static_cast<double> (viewportWidth));
        const double delta = (std::abs (wheel.deltaX) > std::abs (wheel.deltaY) ? -wheel.deltaX : -wheel.deltaY) * 180.0;
        gridScrollX = juce::jlimit (0.0, maxScroll, gridScrollX + delta);
        repaint();
    }
}
